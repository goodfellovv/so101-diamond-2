"""Collect first-grasp DAgger corrections and evaluate paired direct ACT policies."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from camera_rig import FULL_LIMIT, STATE_SPEC, plan_continuous, write_json  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from so101_diamond.expert import Expert, ExpertFailure, cube_order  # noqa: E402
from so101_diamond.learning import (  # noqa: E402
    TASK,
    _batch_policy,
    _evaluate_batch,
    _load_act,
    _observation_setup,
    _summary,
)
from so101_diamond.scene import JOINTS, OPTIMIZED_CAMERAS  # noqa: E402
from so101_diamond.sim import FACE_NAMES, FPS, PLACEMENT_DOMAINS, DiamondSim  # noqa: E402

CAMERAS = OPTIMIZED_CAMERAS[:2]
IMAGE_SIZE = 224
CHUNK_SIZE = 48
ACTION_STEPS = 4
LIFT_HEIGHT = 0.060
LIFT_HOLD = 10
LIFT_LIMIT = 240
RECOVERY_LIMIT = 240
TRAIN_START = {"grid": 610_000, "continuous": 710_000}
TEST_START = {"grid": 2_540_000, "continuous": 2_640_000}
SMOKE_START = {"grid": 810_000, "continuous": 820_000}
FAILURES = ("approach", "empty_grasp", "slip")
JAWS = ("fixed_jaw_box1", "fixed_jaw_box2", "fixed_pad", "moving_jaw_box1", "moving_pad")
REPO_ID = "local/so101-first-grasp"


def roster(starts, per_domain):
    return [
        dict(seed=starts[domain] + i, group=FACE_NAMES[i % len(FACE_NAMES)], domain=domain)
        for domain in PLACEMENT_DOMAINS
        for i in range(per_domain)
    ]


def reset(sim, case):
    sim.reset(case["seed"], case["group"], domain=case["domain"])


def integration_state(sim):
    state = np.empty(mujoco.mj_stateSize(sim.model, STATE_SPEC))
    mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)
    return state


def restore(sim, case, state):
    reset(sim, case)
    mujoco.mj_setState(sim.model, sim.data, state, STATE_SPEC)
    mujoco.mj_forward(sim.model, sim.data)
    # Preserve the original warm start after recomputing the derived pose and contacts.
    mujoco.mj_setState(sim.model, sim.data, state, STATE_SPEC)


class LiftTracker:
    def __init__(self, sim):
        self.sim = sim
        self.jaws = {sim.model.geom(name).id for name in JAWS}
        self.cube_ids = {body: idx for idx, body in enumerate(sim.cubes)}
        self.held = np.zeros(len(sim.cubes), dtype=bool)
        self.streak = np.zeros(len(sim.cubes), dtype=int)

    def update(self):
        self.held[:] = False
        bodies = self.sim.model.geom_bodyid
        for contact in self.sim.data.contact:
            a, b = contact.geom1, contact.geom2
            if b in self.jaws:
                a, b = b, a
            if a in self.jaws and (idx := self.cube_ids.get(bodies[b])) is not None:
                self.held[idx] = True
        high = self.sim.cube_positions[:, 2] > LIFT_HEIGHT
        self.streak = np.where(self.held & high, self.streak + 1, 0)


class FirstLift:
    def __init__(self, sim, case, *, collect):
        reset(sim, case)
        self.sim = sim
        self.case = case
        self.collect = collect
        self.tracker = LiftTracker(sim)
        self.target = int(cube_order(sim)[0])
        self.pinch = sim.model.site("pinch").id
        self.step = 0
        self.max_height = sim.cube_positions[:, 2]
        self.snapshots = {}
        self.raised = np.zeros(len(sim.cubes), dtype=bool)
        self.release_ticks = np.zeros(len(sim.cubes), dtype=int)
        self.had_contact = False
        self.closed = False
        self.lifted = None

    def capture(self, kind, cube):
        if kind not in self.snapshots:
            self.snapshots[kind] = (
                dict(**self.case, kind=kind, target=cube, snapshot_tick=self.step),
                integration_state(self.sim),
            )

    def find_failures(self, action):
        sim = self.sim
        positions = sim.cube_positions
        held = self.tracker.held
        self.had_contact |= bool(held.any())
        self.raised |= held & (positions[:, 2] > 0.034)
        self.release_ticks = np.where(self.raised & ~held, self.release_ticks + 1, 0)
        slipped = np.flatnonzero(
            (self.release_ticks >= 2) & (positions[:, 2] < self.max_height - 0.006)
        )
        if slipped.size:
            self.capture("slip", int(slipped[0]))
        pinch = sim.data.site_xpos[self.pinch]
        close = action[-1] < 0.18 and sim.state[-1] < 0.235 and pinch[2] < 0.095
        if close and not held.any() and not self.raised.any():
            self.capture("empty_grasp", self.target)
        self.closed |= close
        miss = (
            self.step >= 8
            and pinch[2] < 0.047
            and np.linalg.norm(positions[:, :2] - pinch[:2], axis=1).min() > 0.030
        )
        if not self.had_contact and not self.closed and (miss or self.step == 100):
            self.capture("approach", self.target)

    def run_chunk(self, actions):
        for action in actions[: LIFT_LIMIT - self.step]:
            self.sim.step(action)
            self.step += 1
            self.tracker.update()
            self.max_height = np.maximum(self.max_height, self.sim.cube_positions[:, 2])
            lifted = np.flatnonzero(self.tracker.streak >= LIFT_HOLD)
            if lifted.size:
                self.lifted = int(lifted[0])
                return True
            if self.collect:
                self.find_failures(action)
        return self.step == LIFT_LIMIT

    def result(self):
        return dict(
            **self.case,
            arm_profile=self.sim.layout.arm_profile,
            success=self.lifted is not None,
            steps=self.step,
            first_lifted_cube=self.lifted,
            expert_first_cube=self.target,
            matches_expert_order=self.lifted == self.target,
            max_cube_height_m=float(self.max_height.max()),
            max_expert_first_height_m=float(self.max_height[self.target]),
            snapshot_ticks={
                kind: case["snapshot_tick"] for kind, (case, _) in self.snapshots.items()
            },
        )


def load_actor(checkpoint, device):
    actor = _load_act(str(checkpoint), device)
    config = actor[0].config
    expected = {"observation.state", *(f"observation.images.{camera}" for camera in CAMERAS)}
    inputs = config.input_features
    if (
        config.type != "act"
        or set(inputs) != expected
        or tuple(inputs["observation.state"].shape) != (len(JOINTS),)
        or _observation_setup(config) != (CAMERAS, IMAGE_SIZE)
        or config.chunk_size != CHUNK_SIZE
        or config.n_action_steps != ACTION_STEPS
        or config.temporal_ensemble_coeff is not None
    ):
        raise ValueError(
            "Expected the direct two-camera, 48-command ACT with four actions per query"
        )
    return actor


def lift_rollouts(actor, cases, batch_size, *, collect=False):
    size = min(batch_size, len(cases))
    predict, reset_slot = _batch_policy(*actor, slots=size)
    first = DiamondSim(IMAGE_SIZE, cameras=CAMERAS)
    sims = [first] + [
        DiamondSim(IMAGE_SIZE, model=first.model, cameras=CAMERAS) for _ in range(size - 1)
    ]
    with (
        mujoco.Renderer(first.model, IMAGE_SIZE, IMAGE_SIZE) as renderer,
        ThreadPoolExecutor(max_workers=min(size, os.cpu_count() or 1)) as pool,
    ):
        for batch in batched(cases, size):
            active = {i: FirstLift(sims[i], case, collect=collect) for i, case in enumerate(batch)}
            for i in active:
                reset_slot(i)
            while active:
                slots = list(active)
                episodes = list(active.values())
                observations = [ep.sim.observe(renderer=renderer) for ep in episodes]
                commands = predict(observations, slots)
                finished = pool.map(FirstLift.run_chunk, episodes, commands)
                for slot, ep, done in zip(slots, episodes, finished, strict=True):
                    if done:
                        row = ep.result()
                        del active[slot]
                        yield row, ep.snapshots if not row["success"] else {}


class Recovered(Exception):
    """The teacher reached the stable lift criterion on its last control tick."""


class RecoveryExpert(Expert):
    def __init__(self, sim, target):
        super().__init__(sim)
        self.lift_target = target
        self.tracker = LiftTracker(sim)

    def _step(self, action):
        super()._step(action)
        self.tracker.update()
        if self.tracker.streak[self.lift_target] >= LIFT_HOLD:
            raise Recovered
        if len(self.action_log) >= RECOVERY_LIMIT:
            raise ExpertFailure("Recovery reached the tick limit")


def recover(sim, case, state):
    restore(sim, case, state)
    teacher = RecoveryExpert(sim, case["target"])
    try:
        teacher.recover_first_lift(case["target"])
    except Recovered:
        return np.stack(teacher.action_log), integration_state(sim), None
    except ExpertFailure as error:
        return None, None, str(error)
    return None, None, "Recovery ended without a stable lift"


def counts(rows):
    totals = Counter(row["kind"] for row in rows)
    return {kind: totals[kind] for kind in FAILURES}


def collect(args):
    args.output.mkdir(parents=True, exist_ok=True)
    actor = load_actor(args.checkpoint, args.device)
    cases = roster(SMOKE_START if args.smoke else TRAIN_START, args.per_domain)
    rollouts, rows, states, tapes, final = [], [], [], [], []
    with DiamondSim() as sim:
        for rollout, snapshots in lift_rollouts(actor, cases, args.batch_size, collect=True):
            rollouts.append(rollout)
            for case, state in snapshots.values():
                actions, end, error = recover(sim, case, state)
                states.append(state)
                row = dict(**case, frames=0 if error else len(actions), error=error)
                rows.append(row)
                if error is None:
                    tapes.append(actions)
                    final.append(end)
            print(json.dumps(rollout), flush=True)
    accepted = [row for row in rows if row["error"] is None]
    report = dict(
        rollouts=rollouts,
        snapshots=rows,
        collected=counts(rows),
        accepted=counts(accepted),
        accepted_frames={
            kind: sum(row["frames"] for row in accepted if row["kind"] == kind) for kind in FAILURES
        },
    )
    np.savez_compressed(
        args.output / "corrections.npz",
        states=np.asarray(states),
        actions=np.concatenate(tapes) if tapes else np.empty((0, len(JOINTS)), dtype=np.float32),
        terminal_states=np.asarray(final),
    )
    write_json(args.output / "collection.json", report)
    print(json.dumps({key: report[key] for key in ("collected", "accepted", "accepted_frames")}))


def demo_plans(archive, generation, workers, smoke):
    demos = json.loads(generation.read_text())["episodes"]
    with np.load(archive, allow_pickle=False) as source:
        offsets = np.r_[0, np.cumsum(source["lengths"])]
        actions = source["actions"]
        tapes = {
            (int(seed), group): actions[start:stop]
            for seed, group, start, stop in zip(
                source["seeds"], source["groups"], offsets[:-1], offsets[1:], strict=True
            )
        }
    if smoke:
        demos = [row for row in demos if row["group"] in FACE_NAMES][:3] + [
            next(row for row in demos if row["domain"] == "continuous" and row["group"] == group)
            for group in FACE_NAMES
        ]
    requests = [(row["seed"], row["group"]) for row in demos if row["domain"] == "continuous"]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for request, result in zip(requests, pool.map(plan_continuous, requests), strict=True):
            if result is None:
                raise RuntimeError(f"Could not regenerate baseline demo {request}")
            tapes[request] = result[-1]
    for row in demos:
        tape = tapes[row["seed"], row["group"]]
        if row["domain"] == "grid" and len(tape) != row["frames"]:
            raise RuntimeError(f"Archived frame count changed for seed {row['seed']}")
        yield dict(row, reference_frames=row["frames"], frames=len(tape)), tape


class PrefixComplete(Exception):
    """The last action in an ordinary demonstration prefix has been recorded."""


class PrefixExpert(Expert):
    def __init__(self, sim, length):
        super().__init__(sim)
        self.length = length

    def _step(self, action):
        super()._step(action)
        if len(self.action_log) == self.length:
            raise PrefixComplete


def normal_prefix(request):
    (domain, seed, group), length = request
    with DiamondSim() as sim:
        sim.reset(seed, group, domain=domain)
        teacher = PrefixExpert(sim, length)
        try:
            teacher.run()
        except PrefixComplete:
            return np.stack(teacher.action_log)
        except ExpertFailure:
            return None
    return None


def control_plans(accepted, demos, workers):
    def key(row):
        return row["domain"], row["seed"], row["group"]

    lengths = {}
    for row in accepted:
        layout = key(row)
        lengths[layout] = max(lengths.get(layout, 0), row["frames"])
    requests = list(lengths.items())
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        prefixes = dict(zip(lengths, pool.map(normal_prefix, requests), strict=True))

    for i, row in enumerate(accepted):
        tape = prefixes[key(row)]
        case = row
        if tape is None:
            candidates = [
                (demo, actions)
                for demo, actions in demos
                if demo["domain"] == row["domain"] and demo["group"] == row["group"]
            ]
            case, tape = candidates[i % len(candidates)]
        yield case, tape[: row["frames"]]


def create_dataset(root):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    joint = {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)}
    features = {
        "observation.state": joint.copy(),
        "action": joint.copy(),
        **{
            f"observation.images.{camera}": {
                "dtype": "video",
                "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
                "names": ["height", "width", "channels"],
            }
            for camera in CAMERAS
        },
    }
    return LeRobotDataset.create(
        repo_id=REPO_ID,
        root=root,
        fps=FPS,
        features=features,
        robot_type="so101",
        use_videos=True,
        streaming_encoding=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="ultrafast", g=2, crf=15),
        encoder_threads=1,
    )


def record_tape(dataset, sim, actions, *, target=None):
    tracker = LiftTracker(sim) if target is not None else None
    for action in actions:
        dataset.add_frame({**sim.observe(), "action": action, "task": TASK})
        sim.step(action)
        if tracker is not None:
            tracker.update()
    if tracker is not None and tracker.streak[target] < LIFT_HOLD:
        raise RuntimeError("Replayed recovery did not reach the lift criterion")
    dataset.save_episode()


def record(args):
    collected = json.loads((args.collection / "collection.json").read_text())
    accepted = [row for row in collected["snapshots"] if row["error"] is None]
    if not accepted:
        raise RuntimeError("No accepted expert recoveries to record")
    demos = list(demo_plans(args.archive, args.generation, args.workers, args.smoke))
    pair_plans = list(control_plans(accepted, demos, args.workers))
    same_seed = sum(
        case["seed"] == row["seed"] for row, (case, _) in zip(accepted, pair_plans, strict=True)
    )
    print(f"Matched control prefixes on the same seed for {same_seed}/{len(accepted)} pairs")
    dataset = create_dataset(args.output)
    base_frames = 0
    common_rows = []
    try:
        with DiamondSim(IMAGE_SIZE, cameras=CAMERAS) as sim:
            for case, actions in demos:
                reset(sim, case)
                if args.smoke:
                    actions = actions[:96]
                record_tape(dataset, sim, actions)
                if not args.smoke and not sim.succeeded:
                    raise RuntimeError(
                        f"Replay did not complete the assembly for seed {case['seed']}"
                    )
                base_frames += len(actions)
                common_rows.append(dict(case, frames=len(actions)))
                print(f"Recorded normal seed {case['seed']} ({base_frames} frames)", flush=True)
            for case, actions in pair_plans:
                reset(sim, case)
                record_tape(dataset, sim, actions)
            with np.load(args.collection / "corrections.npz", allow_pickle=False) as archive:
                states = archive["states"]
                actions = archive["actions"]
                offset = 0
                ending = iter(archive["terminal_states"])
                for case, state in zip(collected["snapshots"], states, strict=True):
                    if case["error"] is not None:
                        continue
                    restore(sim, case, state)
                    np.testing.assert_array_equal(integration_state(sim), state)
                    stop = offset + case["frames"]
                    record_tape(dataset, sim, actions[offset:stop], target=case["target"])
                    np.testing.assert_array_equal(integration_state(sim), next(ending))
                    offset = stop
                if offset != len(actions) or next(ending, None) is not None:
                    raise RuntimeError("Recovery archive contains unreferenced frames or states")
    finally:
        dataset.finalize()
    supplement = sum(row["frames"] for row in accepted)
    if dataset.num_frames != base_frames + 2 * supplement:
        raise RuntimeError("Training frame counts differ from the paired manifest")
    write_json(
        args.output / "pairs.json",
        dict(
            common_episodes=len(demos),
            common_frames=base_frames,
            common=common_rows,
            supplemental_frames=supplement,
            pairs=[
                dict(
                    **row,
                    control_seed=demo["seed"],
                    control_episode=len(demos) + i,
                    dagger_episode=len(demos) + len(accepted) + i,
                )
                for i, (row, (demo, _)) in enumerate(zip(accepted, pair_plans, strict=True))
            ],
        ),
    )


def evaluate(args):
    cases = json.loads(args.roster.read_text())["cases"]
    actor = load_actor(args.checkpoint, args.device)
    if args.full:
        rows = []
        for domain in PLACEMENT_DOMAINS:
            requests = [(case["seed"], case["group"]) for case in cases if case["domain"] == domain]
            with DiamondSim(IMAGE_SIZE, cameras=CAMERAS) as sim:
                for row in _evaluate_batch(
                    actor, sim, requests, FULL_LIMIT, args.batch_size, domain
                ):
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    else:
        rows = [row for row, _ in lift_rollouts(actor, cases, args.batch_size)]
    rows.sort(key=lambda row: (row["domain"], row["seed"]))
    write_json(
        args.output,
        dict(
            checkpoint=str(args.checkpoint),
            limit=FULL_LIMIT if args.full else LIFT_LIMIT,
            overall=_summary(sum(row["success"] for row in rows), len(rows)),
            episodes=rows,
        ),
    )


def paired(control, dagger):
    def by_seed(rows):
        return {(row["domain"], row["seed"], row["group"]): row["success"] for row in rows}

    a, b = by_seed(control), by_seed(dagger)
    if len(a) != len(control) or len(b) != len(dagger) or a.keys() != b.keys():
        raise ValueError("Paired evaluations must contain the same unique initial layouts")
    gains = [key for key in sorted(a) if not a[key] and b[key]]
    losses = [key for key in sorted(a) if a[key] and not b[key]]
    discordant = len(gains) + len(losses)
    return dict(
        control=_summary(sum(a.values()), len(a)),
        dagger=_summary(sum(b.values()), len(b)),
        difference=(len(gains) - len(losses)) / len(a),
        gains=len(gains),
        losses=len(losses),
        gain_cases=gains,
        loss_cases=losses,
        mcnemar_exact_two_sided=binomtest(len(gains), discordant).pvalue if discordant else 1.0,
    )


def compare(args):
    control, dagger = (
        json.loads(path.read_text())["episodes"] for path in (args.control, args.dagger)
    )
    result = paired(control, dagger)
    result["by_domain"] = {
        domain: paired(
            [row for row in control if row["domain"] == domain],
            [row for row in dagger if row["domain"] == domain],
        )
        for domain in PLACEMENT_DOMAINS
    }
    write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("gains", "losses", "difference")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("roster")
    prepare.add_argument("output", type=Path)
    prepare.set_defaults(
        run=lambda args: write_json(
            args.output,
            dict(
                lift_height_m=LIFT_HEIGHT,
                lift_hold_ticks=LIFT_HOLD,
                lift_limit=LIFT_LIMIT,
                full_limit=FULL_LIMIT,
                cases=roster(TEST_START, 32),
            ),
        )
    )
    collecting = commands.add_parser("collect")
    collecting.add_argument("checkpoint", type=Path)
    collecting.add_argument("output", type=Path)
    collecting.add_argument("--per-domain", type=int, default=96)
    collecting.add_argument("--smoke", action="store_true")
    collecting.set_defaults(run=collect)
    evaluating = commands.add_parser("evaluate")
    evaluating.add_argument("checkpoint", type=Path)
    evaluating.add_argument("roster", type=Path)
    evaluating.add_argument("output", type=Path)
    evaluating.add_argument("--full", action="store_true")
    evaluating.set_defaults(run=evaluate)
    for command in (collecting, evaluating):
        command.add_argument("--device", default="cuda")
        command.add_argument("--batch-size", type=int, default=16)
    dataset = commands.add_parser("record")
    for key in ("archive", "generation", "collection", "output"):
        dataset.add_argument(key, type=Path)
    dataset.add_argument("--workers", type=int, default=6)
    dataset.add_argument("--smoke", action="store_true")
    dataset.set_defaults(run=record)
    comparison = commands.add_parser("compare")
    for key in ("control", "dagger", "output"):
        comparison.add_argument(key, type=Path)
    comparison.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
