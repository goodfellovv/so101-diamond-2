"""Paired camera experiment for direct LeRobot ACT in the Diamond scene."""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

# MuJoCo chooses the renderer backend at import time.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from so101_diamond.cube_labels import CUBE_POSE, POSE_COLUMNS, encode_cube_poses  # noqa: E402
from so101_diamond.expert import Expert, ExpertFailure  # noqa: E402
from so101_diamond.learning import (  # noqa: E402
    _batch_policy,
    _evaluate_batch,
    _load_act,
    _observation_setup,
    _plan,
    _record_episode,
    _single_policy,
    _summary,
)
from so101_diamond.scene import CAMERAS, HALF_CUBE, JOINTS, OPTIMIZED_CAMERAS  # noqa: E402
from so101_diamond.sim import FACE_NAMES, FPS, HOLD_STEPS, DiamondSim  # noqa: E402

IMAGE_SIZE = 224
DOMAINS = ("grid", "continuous")
HELD_LIMIT = 220
FULL_LIMIT = 3600
GRIPPER_OPEN = 0.28
PINCH_CLEARANCE = 0.04
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
TEST_STARTS = {"grid": 2_331_000, "continuous": 2_441_000}
ENV_STATE = "observation.environment_state"


def write_json(path, report):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def replay_archive(request):
    seed, group, actions = request
    with DiamondSim() as sim:
        sim.reset(seed, group)
        for action in actions:
            sim.step(action)
        return (seed, group, "grid", actions) if sim.succeeded else None


def plan_continuous(request):
    seed, group = request
    with DiamondSim() as sim:
        result = _plan(sim, seed, group, domain="continuous")
    if result.actions is not None:
        return seed, group, "continuous", result.actions
    return None


def quotas(count):
    return dict(zip(FACE_NAMES, (count // 3 + (i < count % 3) for i in range(3)), strict=True))


def collect_feasible(pool, worker, start, count):
    if count == 0:
        return []
    remaining = quotas(count)
    selected = []
    requests = ((start + i, FACE_NAMES[i % 3]) for i in range(count * 9))
    for batch in batched(requests, 24):
        eligible = [request for request in batch if remaining[request[1]] > 0]
        for (_, group), case in zip(eligible, pool.map(worker, eligible), strict=True):
            if case is not None and remaining[group] > 0:
                remaining[group] -= 1
                selected.append(case)
        if not any(remaining.values()):
            return selected
    raise RuntimeError(f"Could not fill all group quotas {remaining}")


def rgb_dataset(args):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.dataset_tools import modify_features
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    with np.load(args.archive, allow_pickle=False) as source:
        archived = list(
            zip(
                source["seeds"].tolist(),
                source["groups"].tolist(),
                np.split(source["actions"], np.cumsum(source["lengths"])[:-1]),
                strict=True,
            )
        )
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        replays = list(pool.map(replay_archive, archived))
        rejected = [row[0] for row, result in zip(archived, replays, strict=True) if result is None]
        plans = [row for row in replays if row is not None]
        print(f"Archive replays {len(plans)}/{len(archived)}", flush=True)
        plans.extend(collect_feasible(pool, plan_continuous, 430_000, args.continuous))

    joint = {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)}
    features = {
        "observation.state": joint.copy(),
        "action": joint.copy(),
        CUBE_POSE: {"dtype": "float32", "shape": (len(POSE_COLUMNS),), "names": POSE_COLUMNS},
    }
    for camera in OPTIMIZED_CAMERAS:
        features[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
            "names": ["height", "width", "channels"],
        }
    dataset = LeRobotDataset.create(
        repo_id="local/so101-rig-rgb3",
        root=root / "rgb3",
        fps=FPS,
        features=features,
        robot_type="so101",
        use_videos=True,
        streaming_encoding=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="ultrafast", g=2, crf=15),
        encoder_threads=1,
    )
    rows = []
    try:
        with DiamondSim(IMAGE_SIZE, cameras=OPTIMIZED_CAMERAS) as sim:
            for seed, group, domain, actions in plans:
                sim.reset(seed, group, domain=domain)
                _record_episode(dataset, sim, actions, seed)
                rows.append(dict(seed=seed, group=group, domain=domain, frames=len(actions)))
                print(f"Recorded {len(rows)}/{len(plans)} {domain} seed {seed}", flush=True)
    finally:
        dataset.finalize()

    source = LeRobotDataset("local/so101-rig-rgb3", root=root / "rgb3")
    two = modify_features(
        source,
        remove_features=f"observation.images.{OPTIMIZED_CAMERAS[-1]}",
        output_dir=root / "rgb2",
        repo_id="local/so101-rig-rgb2",
    )
    assert source.num_frames == two.num_frames == sum(row["frames"] for row in rows)
    assert source.num_episodes == two.num_episodes == len(rows)
    write_json(root / "generation.json", dict(episodes=rows, rejected_archive_seeds=rejected))


def oracle_dataset(args):
    """Add simulator poses to the three-camera inputs for a diagnostic only."""
    import pyarrow.parquet as pq
    import torch
    from lerobot.configs import PreTrainedConfig
    from lerobot.configs.types import NormalizationMode
    from lerobot.datasets.dataset_tools import modify_features
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.feature_utils import dataset_to_policy_features
    from safetensors.torch import load_file

    source = LeRobotDataset("local/so101-rig-rgb3", root=args.rgb3)
    table = pq.read_table(args.rgb3 / "data", columns=["index", CUBE_POSE]).sort_by(
        [("index", "ascending")]
    )
    assert np.array_equal(table["index"].to_numpy(), np.arange(source.num_frames))
    poses = np.asarray(table[CUBE_POSE].combine_chunks().values).reshape(-1, len(POSE_COLUMNS))
    dataset = modify_features(
        source,
        add_features={ENV_STATE: (poses, source.meta.features[CUBE_POSE])},
        remove_features=CUBE_POSE,
        output_dir=args.output,
        repo_id="local/so101-rig-oracle",
    )

    config = PreTrainedConfig.from_pretrained(str(args.warm), cli_overrides=["--device=cpu"])
    assert config.type == "act"
    features = dataset_to_policy_features(dataset.meta.features)
    config.input_features = {key: value for key, value in features.items() if key != "action"}
    config.pretrained_backbone_weights = None
    config.normalization_mapping["ENV"] = NormalizationMode.IDENTITY
    torch.manual_seed(2026)
    policy = ACTPolicy(config)
    weights = load_file(args.warm / "model.safetensors")
    target = policy.state_dict()
    position = "model.encoder_1d_feature_pos_embed.weight"
    new_projection = {
        "model.encoder_env_state_input_proj.weight",
        "model.encoder_env_state_input_proj.bias",
    }
    assert set(target) - set(weights) == new_projection
    for name, value in weights.items():
        if name == position:
            assert target[name].shape[0] == value.shape[0] + 1
            target[name][:-1].copy_(value)
        else:
            assert target[name].shape == value.shape
            target[name] = value
    policy.load_state_dict(target, strict=True)
    policy.save_pretrained(args.initializer)
    pre, post = make_pre_post_processors(policy_cfg=config, dataset_stats=dataset.meta.stats)
    pre.save_pretrained(args.initializer)
    post.save_pretrained(args.initializer)


class HeldExpert(Expert):
    """Record the first final-slot lift and the controls up to compression."""

    def __init__(self, sim):
        super().__init__(sim)
        self.capturing = False
        self.held = None
        self.compression_at = None

    def _place(self, idx, slot):
        self.capturing = slot == 3 and self.held is None
        try:
            return super()._place(idx, slot)
        finally:
            self.capturing = False

    def _pick(self, idx, pos, rotation):
        result = super()._pick(idx, pos, rotation)
        if self.capturing and self.held is None:
            state = np.empty(mujoco.mj_stateSize(self.sim.model, STATE_SPEC))
            mujoco.mj_getState(self.sim.model, self.sim.data, state, STATE_SPEC)
            order = [int(cube) for cube in (*self.placed, idx)]
            self.held = state, order, len(self.action_log)
        return result

    def _compress(self):
        self.compression_at = len(self.action_log)
        return super()._compress()


def restore(sim, case):
    sim.reset(case["seed"], case["group"], domain=case["domain"])
    mujoco.mj_setState(sim.model, sim.data, np.asarray(case["held_state"]), STATE_SPEC)
    mujoco.mj_forward(sim.model, sim.data)


def robot_touches_cube(sim):
    background = (0, *sim.cubes)
    for contact in sim.data.contact:
        left, right = sim.model.geom_bodyid[[contact.geom1, contact.geom2]]
        if (left in sim.cubes and right not in background) or (
            right in sim.cubes and left not in background
        ):
            return True
    return False


def held_staged(expert, order):
    sim = expert.sim
    if sim.state[-1] < GRIPPER_OPEN or sim.data.site_xpos[expert.site, 2] < PINCH_CLEARANCE:
        return False
    if robot_touches_cube(sim):
        return False
    return all(expert._staged(cube, slot) for slot, cube in enumerate(order))


def witness(request, *, domain):
    seed, group = request
    with DiamondSim() as sim:
        sim.reset(seed, group, domain=domain)
        actor = HeldExpert(sim)
        try:
            success = actor.run()
        except ExpertFailure:
            return None
        if not success or len(actor.action_log) > FULL_LIMIT or actor.held is None:
            return None
        state, order, step = actor.held
        case = dict(domain=domain, seed=seed, group=group, order=order, held_state=state.tolist())
        restore(sim, case)
        tape = actor.action_log[step : actor.compression_at]
        if not tape:
            return None
        stable = 0
        for tick in range(HELD_LIMIT):
            sim.step(tape[min(tick, len(tape) - 1)])
            stable = stable + 1 if held_staged(actor, order) else 0
            if stable >= HOLD_STEPS:
                return dict(
                    **case, expert_held_ticks=tick + 1, expert_full_ticks=len(actor.action_log)
                )
    return None


def prepare_roster(args):
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        cases = []
        for domain in DOMAINS:
            start = TEST_STARTS[domain] + args.offset
            cases.extend(
                collect_feasible(pool, partial(witness, domain=domain), start, args.per_domain)
            )
            print(f"Certified {args.per_domain} cases for {domain}", flush=True)
    write_json(args.output, dict(cases=cases, held_limit=HELD_LIMIT, full_limit=FULL_LIMIT))


@dataclass
class HeldRollout:
    expert: Expert
    case: dict
    ticks: int = 0
    stable: int = 0
    first_open: dict | None = None

    def run_chunk(self, commands):
        sim = self.expert.sim
        order = self.case["order"]
        fourth = order[-1]
        for command in commands[: HELD_LIMIT - self.ticks]:
            sim.step(command)
            self.ticks += 1
            if self.first_open is None and sim.state[-1] >= GRIPPER_OPEN:
                position = sim.cube_positions[fourth]
                orientation = sim.goal_rotations[3].inv() * sim.cube_rotations[fourth]
                self.first_open = {
                    "step": self.ticks,
                    "xy_error_m": float(np.linalg.norm(position[:2] - self.expert._staging_xy(3))),
                    "height_error_m": float(abs(position[2] - HALF_CUBE)),
                    "orientation_error_deg": float(np.rad2deg(orientation.magnitude())),
                }
            self.stable = self.stable + 1 if held_staged(self.expert, order) else 0
            if self.stable >= HOLD_STEPS or self.ticks == HELD_LIMIT:
                return {
                    **{key: self.case[key] for key in ("seed", "group", "domain")},
                    "success": self.stable >= HOLD_STEPS,
                    "steps": self.ticks,
                    "retained_prior_slots": sum(
                        bool(self.expert._staged(cube, slot)) for slot, cube in enumerate(order[:3])
                    ),
                    "fourth_staged_at_end": bool(self.expert._staged(fourth, 3)),
                    "first_open": self.first_open,
                }
        return None


def evaluate_held(actor, cases, batch_size, cameras, image_size, *, oracle=False):
    results = []
    with (
        DiamondSim(image_size, cameras=cameras) as first,
        mujoco.Renderer(first.model, image_size, image_size) as renderer,
        ThreadPoolExecutor(max_workers=batch_size) as pool,
    ):
        sims = [first] + [
            DiamondSim(image_size, cameras=cameras, model=first.model)
            for _ in range(batch_size - 1)
        ]
        predict, reset = _batch_policy(*actor, slots=batch_size)
        for batch in batched(cases, batch_size):
            active = {}
            for i, case in enumerate(batch):
                restore(sims[i], case)
                reset(i)
                active[i] = HeldRollout(Expert(sims[i]), case)
            while active:
                slots = list(active)
                images = [sims[i].observe(renderer=renderer) for i in slots]
                if oracle:
                    for i, observation in zip(slots, images, strict=True):
                        sim = sims[i]
                        observation[ENV_STATE] = encode_cube_poses(
                            sim.cube_positions, sim.cube_rotations.as_matrix()
                        )
                commands = predict(images, slots)
                futures = [
                    pool.submit(rollout.run_chunk, command)
                    for rollout, command in zip(active.values(), commands, strict=True)
                ]
                for i, future in zip(slots, futures, strict=True):
                    if (result := future.result()) is not None:
                        results.append(result)
                        del active[i]
            print(f"Fourth cube {len(results)}/{len(cases)}", flush=True)
    return results


def summarize(rows):
    return _summary(sum(row["success"] for row in rows), len(rows))


def visibility(args):
    cases = json.loads(args.roster.read_text())["cases"]
    views = (*CAMERAS, *OPTIMIZED_CAMERAS)
    rows = []
    with (
        DiamondSim(IMAGE_SIZE, cameras=views) as sim,
        mujoco.Renderer(sim.model, IMAGE_SIZE, IMAGE_SIZE) as renderer,
    ):
        renderer.enable_segmentation_rendering()
        for case in cases:
            restore(sim, case)
            cube = case["order"][-1]
            body = sim.cubes[cube]
            marked = [
                sim.model.geom(f"cube_{cube}_{surface}").id for surface in ("face_4", "triangle")
            ]
            pixels = {}
            for camera in views:
                renderer.update_scene(sim.data, camera=camera, scene_option=sim.render_options)
                segmentation = renderer.render()
                identity = segmentation[..., 0]
                geometry = segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
                ids = identity.clip(0, sim.model.ngeom - 1)
                cube_mask = geometry & (sim.model.geom_bodyid[ids] == body)
                pixels[camera] = dict(
                    cube=int(cube_mask.sum()),
                    marked=int((cube_mask & np.isin(identity, marked)).sum()),
                )
            rows.append(dict(seed=case["seed"], domain=case["domain"], pixels=pixels))
    overview = {}
    for name, cameras in [
        ("legacy", CAMERAS),
        ("rgb2", OPTIMIZED_CAMERAS[:2]),
        ("rgb3", OPTIMIZED_CAMERAS),
    ]:
        top = [max(row["pixels"][view]["marked"] for view in cameras) for row in rows]
        body = [max(row["pixels"][view]["cube"] for view in cameras) for row in rows]
        overview[name] = dict(
            median_cube_pixels=float(np.median(body)),
            median_marked_pixels=float(np.median(top)),
            marked_face_in_view=sum(count > 0 for count in top),
        )
    write_json(args.output, dict(image_size=IMAGE_SIZE, overall=overview, cases=rows))


def compare(args):
    def load_results(variant, scope):
        rows = json.loads((args.results / variant / f"{scope}.json").read_text())["episodes"]
        return {(row["domain"], row["seed"]): row for row in rows}

    comparisons = {}
    for scope in ("held", "full"):
        baseline = load_results("rgb2", scope)
        candidate = load_results("rgb3", scope)
        assert baseline.keys() == candidate.keys()
        gains = sum(not baseline[key]["success"] and candidate[key]["success"] for key in baseline)
        losses = sum(baseline[key]["success"] and not candidate[key]["success"] for key in baseline)
        discordant = gains + losses
        chance = min(
            1.0,
            2
            * sum(math.comb(discordant, i) for i in range(min(gains, losses) + 1))
            / 2**discordant,
        )
        item = dict(
            rgb2=summarize(list(baseline.values())),
            rgb3=summarize(list(candidate.values())),
            gains=gains,
            losses=losses,
            mcnemar_exact_two_sided=chance,
        )
        for variant in ("legacy", "oracle"):
            if (args.results / variant / f"{scope}.json").exists():
                other = load_results(variant, scope)
                assert other.keys() == baseline.keys()
                item[variant] = summarize(list(other.values()))
        comparisons[scope] = item
    write_json(args.results / "comparison.json", comparisons)


def benchmark(args):
    cases = json.loads(args.roster.read_text())["cases"]
    model = _load_act(str(args.checkpoint), args.device)
    config = model[0].config
    cameras, size = _observation_setup(config)
    expected = {"observation.state", *(f"observation.images.{camera}" for camera in cameras)}
    if args.oracle:
        if args.scope != "held":
            raise ValueError("Simulator poses are allowed only for the held-placement diagnostic")
        expected.add(ENV_STATE)
    if config.type != "act" or set(config.input_features) != expected:
        raise ValueError(
            f"Expected direct ACT with exactly these input features {sorted(expected)}"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    context = dict(
        checkpoint=str(args.checkpoint), cameras=cameras, image_size=size, oracle=args.oracle
    )
    if args.scope in ("held", "both"):
        rows = evaluate_held(model, cases, args.batch_size, cameras, size, oracle=args.oracle)
        write_json(
            args.output / "held.json", dict(**context, overall=summarize(rows), episodes=rows)
        )
    if args.scope in ("full", "both"):
        rows = []
        for domain in DOMAINS:
            requests = [(row["seed"], row["group"]) for row in cases if row["domain"] == domain]
            with DiamondSim(size, cameras=cameras) as sim:
                for row in _evaluate_batch(
                    model, sim, requests, FULL_LIMIT, args.batch_size, domain
                ):
                    rows.append(row)
                    print(
                        f"Assembly {len(rows)}/{len(cases)} {domain} seed {row['seed']}", flush=True
                    )
        write_json(
            args.output / "full.json", dict(**context, overall=summarize(rows), episodes=rows)
        )


def trace_full(args):
    """Inspect the first full-test start in each domain and orientation group."""
    samples = {}
    for case in json.loads(args.roster.read_text())["cases"]:
        samples.setdefault((case["domain"], case["group"]), case)
    actor = _load_act(str(args.checkpoint), args.device)
    cameras, size = _observation_setup(actor[0].config)
    act, reset, period = _single_policy(*actor)
    rows = []
    with DiamondSim(size, cameras=cameras) as sim:
        for case in samples.values():
            domain, group, seed = (case[key] for key in ("domain", "group", "seed"))
            sim.reset(seed, group, domain=domain)
            reset()
            expert = Expert(sim)
            staging = np.array([expert._staging_xy(slot) for slot in range(len(sim.cubes))])
            lifted = np.zeros(len(sim.cubes), dtype=bool)
            best_staged = 0
            max_height = float(sim.cube_positions[:, 2].max())
            first_contact = None
            first_lift = None
            first_staging = None
            for step in range(1, FULL_LIMIT + 1):
                if (step - 1) % period == 0:
                    observation = sim.observe()
                done = sim.step(act(observation))
                positions = sim.cube_positions
                if first_contact is None and robot_touches_cube(sim):
                    first_contact = step
                max_height = max(max_height, float(positions[:, 2].max()))
                lifted |= positions[:, 2] > 0.060
                if lifted.any() and first_lift is None:
                    first_lift = step
                if step % period == 0 or done:
                    distances = np.linalg.norm(positions[:, None, :2] - staging, axis=2)
                    nearest = distances.argmin(axis=0)
                    staged = sum(
                        bool(expert._staged(cube, slot)) for slot, cube in enumerate(nearest)
                    )
                    if staged and first_staging is None:
                        first_staging = step
                    best_staged = max(best_staged, staged)
                if done:
                    break
            row = dict(
                domain=domain,
                group=group,
                seed=seed,
                steps=step,
                success=done,
                first_robot_cube_contact_tick=first_contact,
                first_lift_tick=first_lift,
                cubes_lifted=int(lifted.sum()),
                max_cube_height_m=max_height,
                first_staging_tick=first_staging,
                max_simultaneous_staged=best_staged,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_json(args.output, dict(device=args.device, episodes=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("dataset")
    data.add_argument("archive", type=Path)
    data.add_argument("output", type=Path)
    data.add_argument("--continuous", type=int, default=48)
    data.add_argument("--workers", type=int, default=8)
    data.set_defaults(run=rgb_dataset)
    oracle = commands.add_parser("oracle-dataset")
    for name in ("rgb3", "warm", "output", "initializer"):
        oracle.add_argument(name, type=Path)
    oracle.set_defaults(run=oracle_dataset)
    roster = commands.add_parser("roster")
    roster.add_argument("output", type=Path)
    roster.add_argument("--per-domain", type=int, default=32)
    roster.add_argument("--offset", type=int, default=0)
    roster.add_argument("--workers", type=int, default=8)
    roster.set_defaults(run=prepare_roster)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("checkpoint", type=Path)
    evaluate.add_argument("roster", type=Path)
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--scope", choices=("held", "full", "both"), default="both")
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--batch-size", type=int, default=8)
    evaluate.add_argument("--oracle", action="store_true")
    evaluate.set_defaults(run=benchmark)
    trace = commands.add_parser("trace-full")
    trace.add_argument("checkpoint", type=Path)
    trace.add_argument("roster", type=Path)
    trace.add_argument("output", type=Path)
    trace.add_argument("--device", default="cpu")
    trace.set_defaults(run=trace_full)
    comparison = commands.add_parser("compare")
    comparison.add_argument("results", type=Path)
    comparison.set_defaults(run=compare)
    optical = commands.add_parser("visibility")
    optical.add_argument("roster", type=Path)
    optical.add_argument("output", type=Path)
    optical.set_defaults(run=visibility)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
