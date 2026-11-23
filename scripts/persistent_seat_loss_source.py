"""Verify prepared train-only Q receipts leading to a persistent protected-seat loss."""

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from native_held_release import _read_start

from so101_diamond.expert import STAGING_XY_TOLERANCE, STAGING_Z_TOLERANCE, Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _loose_rejection, _restore
from so101_diamond.scene import CUBE_COUNT, HALF_CUBE
from so101_diamond.sim import ANGLE_TOLERANCE

OUTCOME = "native_q_persistent_seat_loss_before_visual_full"
OFFSETS = {"grid": 550_000, "continuous": 560_000}
FACES = ("blue_up", "blue_side", "blue_down")
LOSS_TICKS = 5
LOSS_WINDOW = 40


def _digest(array):
    return sha256(array.tobytes()).hexdigest()


def read_receipts(data, root):
    rows = data["episodes"]
    seeds = [row["seed"] for row in rows]
    sources = {row["manifest"]: row["sha256"] for row in data["sources"]}
    if (
        data["outcome"] != OUTCOME
        or data["split"] != "train"
        or data["official_score_eligible"] is not False
        or data["fixtures_only"] is not True
        or data["label_window_ticks"] != LOSS_WINDOW
        or data["consecutive_loss_ticks"] != LOSS_TICKS
        or data["issued_controls_encoding"] != "row_major_little_endian_float64_actuator_targets"
        or data["accepted_episodes"] != len(rows)
        or len(rows) > data["requested_scenes"]
        or [row["episode_index"] for row in rows] != list(range(len(rows)))
        or len(seeds) != len(set(seeds))
        or seeds != data["training_seeds"]
        or not sources
        or len(sources) != len(data["sources"])
        or any(
            len(value) != 64 or set(value) - set("0123456789abcdef") for value in sources.values()
        )
    ):
        raise ValueError(f"Expected ordered persistent-loss TRAIN receipts in {root}")
    originals = {}
    for name, digest in sources.items():
        path = Path(name)
        if path.is_file():
            payload = path.read_bytes()
            entry = json.loads(payload)
            if (
                sha256(payload).hexdigest() != digest
                or entry["split"] != "train"
                or entry["outcome"] != "expert_prepared_next_slot"
            ):
                raise ValueError(f"Original prepared source changed or is outside TRAIN: {path}")
            originals[name] = entry["episodes"]
    for row in rows:
        _check_lineage(row, sources, originals)
    return rows


def _check_lineage(row, sources, originals):
    seed, domain, slot, face = (
        row["seed"],
        row["domain"],
        row["desired_slot"],
        row["source_target_face"],
    )
    origin = row["source_episode_index"]
    if (
        domain not in OFFSETS
        or type(slot) is not int
        or slot not in range(CUBE_COUNT)
        or face not in FACES
        or face != row["group"]
        or type(seed) is not int
        or row["event"] != OUTCOME
        or row["source_manifest"] not in sources
        or row["staged_cubes"] != CUBE_COUNT - 1
        or type(origin) is not int
        or origin < 0
        or row["source_snapshot"] != f"snapshots/episode-{origin:06d}.npz"
        or row["snapshot"] != f"snapshots/episode-{seed:06d}.npz"
        or row["witness"]["path"] != f"witnesses/seed-{seed:06d}.npz"
    ):
        raise ValueError(f"Invalid prepared scene provenance for seed {seed}")
    first = OFFSETS[domain] + (slot * len(FACES) + FACES.index(face)) * 512
    if not first <= seed < first + 512:
        raise ValueError(f"Prepared seed outside its training vacancy/face block: {seed}")
    source = originals.get(row["source_manifest"])
    if source is None:
        return
    original = source[origin]
    if (
        any(
            original[key] != row[key]
            for key in (
                "seed",
                "domain",
                "group",
                "arm_profile",
                "desired_slot",
                "staged_cubes",
                "occupied_slots",
            )
        )
        or original["episode_index"] != origin
        or original["snapshot"] != row["source_snapshot"]
        or original["target_face"] != face
        or set(row["protected_staged"].values())
        != set(range(CUBE_COUNT)) - {original["target_cube"]}
        or row["prefix_steps"] != original["prefix_steps"] + row["query_receipt"]["tick"]
    ):
        raise ValueError(f"Original prepared start disagrees for seed {seed}")
    path = Path(row["source_manifest"]).parent / original["snapshot"]
    if path.is_file():
        with np.load(path, allow_pickle=False) as snapshot:
            if _digest(snapshot["state"]) != row["source_integration_sha256"]:
                raise ValueError(f"Original prepared integration differs for seed {seed}")


def _geometry(sim, probe, occupied):
    supported, _ = _cube_contacts(sim)
    reasons = {}
    for slot, cube in occupied.items():
        position = sim.cube_positions[cube]
        error = (sim.goal_rotations[slot].inv() * sim.cube_rotations[cube]).magnitude()
        flags = (
            (
                "xy_tolerance",
                np.linalg.norm(position[:2] - probe._staging_xy(slot)) > STAGING_XY_TOLERANCE,
            ),
            ("height_tolerance", abs(position[2] - HALF_CUBE) > STAGING_Z_TOLERANCE),
            ("rotation_tolerance", error > 1.5 * ANGLE_TOLERANCE),
            ("no_table_support", sim.cubes[cube] not in supported),
        )
        reasons[slot] = [name for name, failed in flags if failed]
    return reasons


def _first_loss(sim, probe, occupied, actions):
    if any(_geometry(sim, probe, occupied).values()):
        raise ValueError("Protected geometry was already lost at the starting query")
    streak, onset = dict.fromkeys(sorted(occupied), 0), {}
    for tick, action in enumerate(actions, start=1):
        sim.step(action)
        for slot, reasons in sorted(_geometry(sim, probe, occupied).items()):
            if reasons:
                if streak[slot] == 0:
                    onset[slot] = reasons
                streak[slot] += 1
                if streak[slot] == LOSS_TICKS:
                    return slot, tick - LOSS_TICKS + 1, tick, onset[slot]
            else:
                streak[slot] = 0
    return None


def restore_receipt(sim, root, row, clearance):
    query, label, witness = row["query_receipt"], row["physical_label"], row["witness"]
    occupied = {int(slot): cube for slot, cube in row["protected_staged"].items()}
    if (
        sorted(occupied) != row["occupied_slots"]
        or set(occupied) != set(range(CUBE_COUNT)) - {row["desired_slot"]}
        or len(set(occupied.values())) != CUBE_COUNT - 1
        or any(cube not in range(CUBE_COUNT) for cube in occupied.values())
        or not 0 <= query["tick"] <= row["prefix_steps"] == query["absolute_native_tick"]
        or query["query"] < 1
        or (query["tick"] == 0 and query["integration_sha256"] != row["source_integration_sha256"])
        or label["status"] != "persistent_loss"
        or not 0 < len(set(row["query_rgb_staged_slots"])) < CUBE_COUNT
        or label["slot"] not in occupied
        or not LOSS_TICKS
        <= witness["ticks"]
        == label["confirmed_lead_ticks"]
        <= label["observed_ticks"]
        <= LOSS_WINDOW
        or label["onset_lead_ticks"] != witness["ticks"] - LOSS_TICKS + 1
    ):
        raise ValueError(f"Invalid persistent-loss query or protected goal for seed {row['seed']}")
    sim.layout = SimpleNamespace(**{key: row[key] for key in ("domain", "group", "arm_profile")})
    start = _read_start(sim, root / "generation.json", row)
    _restore(sim, start)
    observation = sim.observe()
    rgb = np.stack([observation[key] for key in CAMERA_KEYS])
    probe = Expert(sim)
    if (
        staged_assignments(probe) != occupied
        or _staging_disturbed(probe, occupied, *_cube_contacts(sim))
        or not np.array_equal(_integration(sim), start.integration)
        or not np.array_equal(observation[STATE], start.joint_history[-1])
        or sim.state.tolist() != query["q_rad"]
        or _digest(sim.state) != query["q_sha256"]
        or sim.data.ctrl[sim.actions].tolist() != query["issued_target"]
        or _digest(start.integration) != query["integration_sha256"]
        or _digest(start.joint_history) != query["joint_history_sha256"]
        or _digest(start.motion_prehistory) != query["motion_prehistory_sha256"]
        or _digest(rgb) != query["rgb_sha256"]
    ):
        raise ValueError(f"Restored query state/history/geometry differs for seed {row['seed']}")
    refusal = _loose_rejection(sim)
    if (
        sim.state[-1] < clearance["jaw_rad"]
        or sim.data.site("pinch").xpos[2] < clearance["pinch_z_m"]
    ):
        refusal = "not_open_and_clear"
    path = (root / witness["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Persistent-loss witness escapes receipt root: {path}")
    with np.load(path, allow_pickle=False) as data:
        actions, terminal = data["actions"], data["terminal"]
        commands = data["raw_query_commands"]
        hold = data["terminal_goal_hold"].item()
        if (
            not np.array_equal(data["rgb"], rgb)
            or actions.shape != (witness["ticks"], len(sim.actions))
            or actions.dtype != np.dtype("<f8")
            or not np.isfinite(actions).all()
            or _digest(actions) != witness["controls_sha256"]
            or _digest(terminal) != witness["terminal_integration_sha256"]
            or commands.ndim != 2
            or not 0 < len(commands) <= 6
            or not np.isfinite(commands).all()
            or _digest(commands) != row["raw_query_commands_sha256"]
        ):
            raise ValueError(f"Persistent-loss Q tape or observation differs in {path}")
    expected = label["slot"], label["onset_lead_ticks"], witness["ticks"], label["onset_reasons"]
    if (
        _first_loss(sim, probe, occupied, actions) != expected
        or not np.array_equal(_integration(sim), terminal)
        or sim._hold != hold
    ):
        raise RuntimeError(f"Controls did not reproduce exact fifth lost-geometry tick in {path}")
    return start, occupied, refusal
