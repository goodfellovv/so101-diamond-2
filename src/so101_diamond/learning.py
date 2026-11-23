"""LeRobot dataset collection and closed-loop ACT evaluation."""

import json
import math
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import cycle, islice
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

from .cube_labels import CUBE_POSE, POSE_COLUMNS, encode_cube_poses
from .expert import Expert, ExpertFailure
from .joint_history import JOINT_HISTORY, JointHistory
from .scene import CAMERAS, JOINTS
from .sim import FACE_NAMES, FPS, IMAGE_SIZE, DiamondSim

TASK = "Assemble a 2 by 2 square of blue faces with all four yellow corners at the center."
SPLIT_START = {"train": 0, "validation": 1_000_000, "test": 2_000_000}
SPLIT_SIZE = 1_000_000

type Observation = dict[str, np.ndarray]


def seeds(split: str, offset: int, count: int) -> range:
    if count < 1 or offset < 0 or offset + count > SPLIT_SIZE:
        raise ValueError(f"Seed range must contain 1 to {SPLIT_SIZE} entries within the split")
    base = SPLIT_START[split]
    return range(base + offset, base + offset + count)


class Demonstration(NamedTuple):
    seed: int
    group: str
    actions: np.ndarray | None
    failure: str


def _plan(
    sim: DiamondSim, seed: int, group: str, *, domain: str = "grid", teacher: type[Expert] = Expert
) -> Demonstration:
    sim.reset(seed, group, domain=domain)
    expert = teacher(sim)
    try:
        success = expert.run()
    except ExpertFailure as error:
        return Demonstration(seed, sim.layout.group, None, str(error))
    if not success:
        return Demonstration(seed, sim.layout.group, None, "assembly outside final tolerances")
    return Demonstration(
        seed, sim.layout.group, np.asarray(expert.action_log, dtype=np.float32), ""
    )


def demonstrations(
    sim: DiamondSim,
    group: str,
    candidates: range,
) -> Iterator[tuple[int, np.ndarray | None, str]]:
    for seed in candidates:
        result = _plan(sim, seed, group)
        yield result.seed, result.actions, result.failure


_worker_sim: DiamondSim | None = None


def _start_worker(simulation: type[DiamondSim]) -> None:
    global _worker_sim
    _worker_sim = simulation()


def _worker_plan(request: tuple[int, str], *, domain: str, teacher: type[Expert]) -> Demonstration:
    assert _worker_sim is not None
    return _plan(_worker_sim, *request, domain=domain, teacher=teacher)


def _plan_candidates(
    sim: DiamondSim,
    requests: Iterator[tuple[int, str]],
    workers: int,
    *,
    domain: str = "grid",
    teacher: type[Expert] = Expert,
) -> Iterator[Demonstration]:
    if workers == 1:
        for request in requests:
            yield _plan(sim, *request, domain=domain, teacher=teacher)
        return
    # Each spawned worker owns a MuJoCo model. No renderer or EGL context is shared.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=_start_worker,
        initargs=(type(sim),),
    ) as pool:
        plan = partial(_worker_plan, domain=domain, teacher=teacher)
        while batch := list(islice(requests, workers * 2)):
            yield from pool.map(plan, batch)


def _group_quotas(group: str, episodes: int) -> dict[str, int]:
    names = FACE_NAMES if group == "mixed" else (group,)
    base, extra = divmod(episodes, len(names))
    return {name: base + int(i < extra) for i, name in enumerate(names)}


def _balanced_requests(remaining: dict[str, int], candidates: range) -> Iterator[tuple[int, str]]:
    groups = cycle(remaining)
    for seed in candidates:
        if not any(remaining.values()):
            return
        yield seed, next(name for name in groups if remaining[name])


def _create_dataset(root: Path, repo_id: str):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    joint_feature = {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)}
    features = {
        "observation.state": joint_feature.copy(),
        "action": joint_feature.copy(),
        CUBE_POSE: {"dtype": "float32", "shape": (len(POSE_COLUMNS),), "names": POSE_COLUMNS},
    }
    for camera in CAMERAS:
        features[f"observation.images.{camera}"] = {
            "dtype": "image",
            "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
            "names": ["height", "width", "channels"],
        }

    return LeRobotDataset.create(
        repo_id=repo_id,
        root=root,
        fps=FPS,
        robot_type="so101",
        features=features,
        use_videos=False,
        image_writer_threads=2,
    )


def _add_replay_frames(
    sim: DiamondSim,
    dataset,
    actions: np.ndarray,
    *,
    joint_history: JointHistory | None = None,
) -> np.ndarray | None:
    contexts = []
    for action in actions:
        if joint_history is not None:
            contexts.append(joint_history.observation())
        poses = encode_cube_poses(sim.cube_positions, sim.cube_rotations.as_matrix())
        dataset.add_frame({**sim.observe(), "action": action, "task": TASK, CUBE_POSE: poses})
        sim.step(action)
        if joint_history is not None:
            joint_history.advance(sim.state)
    return np.stack(contexts) if contexts else None


def collect(
    root: Path,
    repo_id: str,
    group: str,
    episodes: int,
    candidates: range,
    workers: int = 1,
    *,
    domain: str = "grid",
    teacher: type[Expert] = Expert,
    verify: Callable[[DiamondSim], bool] | None = None,
    simulation: type[DiamondSim] = DiamondSim,
    outcome: str = "assembly",
) -> None:
    if workers < 1:
        raise ValueError("workers must be positive")
    quotas = _group_quotas(group, episodes)
    remaining = quotas.copy()
    attempts = dict.fromkeys(quotas, 0)
    failures: dict[str, int] = {}
    plans = []
    accepted = []
    dataset = None
    with simulation() as sim:
        requests = _balanced_requests(remaining, candidates)
        for result in _plan_candidates(sim, requests, workers, domain=domain, teacher=teacher):
            attempts[result.group] += 1
            if result.actions is None:
                category = result.failure.split(":")[0]
                failures[category] = failures.get(category, 0) + 1
            elif remaining[result.group]:
                plans.append(result)
                remaining[result.group] -= 1
                print(
                    f"planned {len(plans)}/{episodes}, {domain}, {result.group}, "
                    f"seed {result.seed}, {len(result.actions)} steps",
                    flush=True,
                )
        if not plans:
            raise RuntimeError(
                f"No successful demonstrations. Attempts {attempts}. Failures {failures}"
            )

        try:
            dataset = _create_dataset(root, repo_id)
            for seed, name, actions, _ in plans:
                sim.reset(seed, name, domain=domain)
                _add_replay_frames(sim, dataset, actions)
                verified = sim.succeeded if verify is None else verify(sim)
                if not verified:
                    raise RuntimeError(f"Demonstration replay diverged for seed {seed}")
                dataset.save_episode()
                accepted.append(
                    {
                        "seed": seed,
                        "group": name,
                        "steps": len(actions),
                        "arm_profile": sim.layout.arm_profile,
                        "domain": sim.layout.domain,
                    }
                )
                print(f"recorded {len(accepted)}/{episodes}, {name}, seed {seed}", flush=True)
        finally:
            if dataset is not None:
                dataset.finalize()
                (root / "generation.json").write_text(
                    json.dumps(
                        {
                            "domain": domain,
                            "outcome": outcome,
                            "episodes": accepted,
                            "requested_by_group": quotas,
                            "attempted_by_group": attempts,
                            "failures": failures,
                        },
                        indent=2,
                    )
                    + "\n"
                )

    if len(accepted) != episodes:
        raise RuntimeError(
            f"Collected {len(accepted)} of {episodes} requested demonstrations. "
            f"Unfilled quotas: {remaining}. Failures: {failures}"
        )


def _load_act(checkpoint: str, device: str):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    from . import configuration_diamond_act  # noqa: F401

    config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=[f"--device={device}"])
    if not isinstance(config, ACTConfig):
        raise ValueError(f"Expected an ACT checkpoint, got {config.type}")
    config.pretrained_backbone_weights = None
    policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config, strict=True)
    preprocess, postprocess = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)}},
    )
    return policy, preprocess, postprocess


def load_policy(
    checkpoint: str,
    device: str,
    *,
    joint_history: JointHistory | None = None,
) -> tuple[Callable[[Observation], np.ndarray], Callable[[], None], int]:
    import torch

    policy, preprocess, postprocess = _load_act(checkpoint, device)
    config = policy.config

    @torch.inference_mode()
    def act(observation: Observation) -> np.ndarray:
        data = {}
        for key, value in observation.items():
            tensor = torch.from_numpy(value)
            if key.startswith("observation.images."):
                tensor = tensor.permute(2, 0, 1).float().div_(255)
            data[key] = tensor
        if joint_history is not None and getattr(config, "use_joint_history", False):
            data[JOINT_HISTORY] = torch.from_numpy(joint_history.observation())
        action = postprocess(policy.select_action(preprocess(data)))
        return action.squeeze(0).cpu().numpy()

    observation_period = config.n_action_steps if config.temporal_ensemble_coeff is None else 1
    return act, policy.reset, observation_period


def _load_batch_policy(
    checkpoint: str, device: str, slots: int
) -> tuple[Callable[[list[Observation], list[int]], np.ndarray], Callable[[int], None], bool]:
    import torch
    from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

    from .pose_memory import PoseMemory

    policy, preprocess, postprocess = _load_act(checkpoint, device)
    config = policy.config
    coefficient = config.temporal_ensemble_coeff
    ensembles = (
        [ACTTemporalEnsembler(coefficient, config.chunk_size) for _ in range(slots)]
        if coefficient is not None
        else []
    )

    period = 1 if coefficient is not None else config.n_action_steps
    pose_memory = PoseMemory(period) if getattr(config, "use_pose_memory", False) else None

    def reset_slot(slot: int) -> None:
        if ensembles:
            ensembles[slot].reset()
        if pose_memory is not None:
            pose_memory.reset(slot)

    @torch.inference_mode()
    def predict(observations: list[Observation], active_slots: list[int]) -> np.ndarray:
        batch = {}
        for key in observations[0]:
            tensor = torch.from_numpy(np.stack([observation[key] for observation in observations]))
            if key.startswith("observation.images."):
                tensor = tensor.permute(0, 3, 1, 2).float().div_(255)
            batch[key] = tensor
        processed = preprocess(batch)
        if pose_memory is None:
            chunks = policy.predict_action_chunk(processed)
        else:
            chunks = policy.predict_action_chunk(
                processed, pose_memory=pose_memory, pose_slots=active_slots
            )
        if ensembles:
            actions = [
                ensembles[slot].update(chunk.unsqueeze(0))
                for slot, chunk in zip(active_slots, chunks, strict=True)
            ]
            commands = torch.cat(actions).unsqueeze(1)
        else:
            commands = chunks[:, : config.n_action_steps]
        return postprocess(commands.flatten(0, 1)).reshape(commands.shape).cpu().numpy()

    return predict, reset_slot, getattr(config, "use_joint_history", False)


def _summary(successes: int, count: int) -> dict:
    measured = successes / count
    z = 1.95996398454
    denom = 1 + z**2 / count
    mean = (measured + z**2 / (2 * count)) / denom
    radius = z * math.sqrt(measured * (1 - measured) / count + z**2 / (4 * count**2)) / denom
    return {
        "successes": successes,
        "episodes": count,
        "success_rate": measured,
        "wilson_95": [max(0, mean - radius), min(1, mean + radius)],
    }


def _episode_result(sim: DiamondSim, seed: int, group: str, success: bool, steps: int) -> dict:
    return {
        "seed": seed,
        "group": group,
        "arm_profile": sim.layout.arm_profile,
        "domain": sim.layout.domain,
        "success": success,
        "steps": steps,
        **sim.goal_pose_metrics(),
    }


class _ProgressScore:
    """Score sustained lifts and released staging after each executed action."""

    def __init__(self, sim: DiamondSim) -> None:
        from .held_placement_eval import _PlacementScore
        from .macro_rollout import _LiftScore

        self.lift = _LiftScore(sim)
        probe = Expert(sim)
        self.placements = [_PlacementScore(probe, cube, {}) for cube in range(len(sim.cubes))]
        self.first_lift_step: int | None = None
        self.first_staging_step: int | None = None
        self.peak_staged = 0

    def observe(self, sim: DiamondSim, step: int) -> None:
        if self.lift.observe(sim) and self.first_lift_step is None:
            self.first_lift_step = step
        staged = {placement.slot for placement in self.placements if placement.observe()}
        self.peak_staged = max(self.peak_staged, len(staged))
        if staged and self.first_staging_step is None:
            self.first_staging_step = step

    def report(self) -> dict[str, int | None]:
        return {
            "first_physics_lift_step": self.first_lift_step,
            "cubes_lifted": int(self.lift.lifted.sum()),
            "peak_strict_staging_count": self.peak_staged,
            "first_strict_staging_step": self.first_staging_step,
        }


def _evaluate_single(
    checkpoint: str,
    device: str,
    requests: list[tuple[int, str]],
    limit: int,
    domain: str,
    *,
    report_progress: bool = False,
) -> Iterator[dict]:
    history = JointHistory()
    act, reset_policy, observation_period = load_policy(checkpoint, device, joint_history=history)
    with DiamondSim() as sim:
        for seed, name in requests:
            sim.reset(seed, name, domain=domain)
            reset_policy()
            history.reset(sim.state)
            progress = _ProgressScore(sim) if report_progress else None
            observation = sim.observe()
            for step in range(limit):
                # LeRobot ACT consumes its queued actions between consecutive observations.
                if step and step % observation_period == 0:
                    observation = sim.observe()
                success = sim.step(act(observation))
                history.advance(sim.state)
                if progress is not None:
                    progress.observe(sim, step + 1)
                if success:
                    break
            result = _episode_result(sim, seed, name, success, step + 1)
            if progress is not None:
                result["progress"] = progress.report()
            yield result


@dataclass
class _Rollout:
    sim: DiamondSim
    seed: int
    group: str
    steps: int = 0
    history: JointHistory | None = None
    progress: _ProgressScore | None = None

    def observe(self, renderer: mujoco.Renderer | None = None) -> Observation:
        observation = self.sim.observe(renderer=renderer)
        if self.history is not None:
            observation[JOINT_HISTORY] = self.history.observation()
        return observation

    def run_chunk(self, actions: np.ndarray, limit: int) -> dict | None:
        for action in actions[: limit - self.steps]:
            success = self.sim.step(action)
            if self.history is not None:
                self.history.advance(self.sim.state)
            self.steps += 1
            if self.progress is not None:
                self.progress.observe(self.sim, self.steps)
            if success or self.steps == limit:
                result = _episode_result(self.sim, self.seed, self.group, success, self.steps)
                if self.progress is not None:
                    result["progress"] = self.progress.report()
                return result
        return None


def _evaluate_batch(
    checkpoint: str,
    device: str,
    requests: list[tuple[int, str]],
    limit: int,
    batch_size: int,
    domain: str,
    *,
    report_progress: bool = False,
) -> Iterator[dict]:
    size = min(batch_size, len(requests))
    predict, reset_slot, use_history = _load_batch_policy(checkpoint, device, size)
    first = DiamondSim()
    # MuJoCo keeps simulation state in MjData. The model is read-only during rollout.
    sims = [first, *(DiamondSim(model=first.model) for _ in range(size - 1))]
    awaiting = iter(requests)
    active: dict[int, _Rollout] = {}

    def refill(slot: int) -> None:
        request = next(awaiting, None)
        if request is None:
            del active[slot]
        else:
            seed, name = request
            sim = sims[slot]
            sim.reset(seed, name, domain=domain)
            reset_slot(slot)
            history = JointHistory() if use_history else None
            if history is not None:
                history.reset(sim.state)
            progress = _ProgressScore(sim) if report_progress else None
            active[slot] = _Rollout(sim, seed, name, history=history, progress=progress)

    for slot in range(size):
        refill(slot)

    # Only the main thread uses GL. Physics threads operate on independent data and join
    # before the next RGB observation or scene reset.
    with (
        mujoco.Renderer(first.model, first.image_size, first.image_size) as renderer,
        ThreadPoolExecutor(max_workers=size) as pool,
    ):
        while active:
            slots = list(active)
            rollouts = list(active.values())
            observations = [rollout.observe(renderer) for rollout in rollouts]
            chunks = predict(observations, slots)
            completed = list(
                pool.map(lambda rollout, chunk: rollout.run_chunk(chunk, limit), rollouts, chunks)
            )
            for slot, result in zip(slots, completed, strict=True):
                if result is not None:
                    yield result
                    refill(slot)


def evaluate(
    checkpoint: str,
    device: str,
    group: str,
    candidates: range,
    limit: int,
    batch_size: int = 1,
    *,
    domain: str = "grid",
    report_progress: bool = False,
) -> dict:
    if batch_size < 1 or limit < 1 or not candidates:
        raise ValueError("Episodes, step limit and batch size must be positive")
    groups = FACE_NAMES if group == "mixed" else (group,)
    requests = list(zip(candidates, cycle(groups), strict=False))
    rollouts = (
        _evaluate_single(checkpoint, device, requests, limit, domain, report_progress=report_progress)
        if batch_size == 1
        else _evaluate_batch(
            checkpoint, device, requests, limit, batch_size, domain, report_progress=report_progress
        )
    )
    by_seed = {}
    for result in rollouts:
        seed, name, steps = result["seed"], result["group"], result["steps"]
        status = "success" if result["success"] else "failure"
        print(f"{seed} {domain} {name} {status} {steps}", flush=True)
        by_seed[seed] = result
    results = [by_seed[seed] for seed in candidates]
    return {
        "checkpoint": checkpoint,
        "domain": domain,
        "max_steps": limit,
        "overall": _summary(sum(ep["success"] for ep in results), len(results)),
        "groups": {
            name: _summary(sum(ep["success"] for ep in selected), len(selected))
            for name in groups
            if (selected := [ep for ep in results if ep["group"] == name])
        },
        "arm_profiles": {
            name: _summary(sum(ep["success"] for ep in selected), len(selected))
            for name in sorted({ep["arm_profile"] for ep in results})
            if (selected := [ep for ep in results if ep["arm_profile"] == name])
        },
        "episodes": results,
    }
