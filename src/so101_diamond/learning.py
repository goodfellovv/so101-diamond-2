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
from tempfile import TemporaryDirectory
from typing import NamedTuple

import mujoco
import numpy as np

from .cube_labels import CUBE_POSE, POSE_COLUMNS, encode_cube_poses
from .expert import Expert, ExpertFailure
from .scene import CAMERAS, JOINTS, OPTIMIZED_CAMERAS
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


def _plan(sim: DiamondSim, seed: int, group: str, *, domain: str = "grid") -> Demonstration:
    sim.reset(seed, group, domain=domain)
    expert = Expert(sim)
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


def _start_worker() -> None:
    global _worker_sim
    _worker_sim = DiamondSim()


def _worker_plan(request: tuple[int, str], *, domain: str) -> Demonstration:
    assert _worker_sim is not None
    return _plan(_worker_sim, *request, domain=domain)


def _plan_candidates(
    sim: DiamondSim, requests: Iterator[tuple[int, str]], workers: int, *, domain: str = "grid"
) -> Iterator[Demonstration]:
    if workers == 1:
        for request in requests:
            yield _plan(sim, *request, domain=domain)
        return
    # Each spawned worker owns a MuJoCo model. No renderer or EGL context is shared.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn"), initializer=_start_worker
    ) as pool:
        plan = partial(_worker_plan, domain=domain)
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


def _create_dataset(root: Path, repo_id: str, sim: DiamondSim):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    joint_feature = {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)}
    features = {
        "observation.state": joint_feature.copy(),
        "action": joint_feature.copy(),
        CUBE_POSE: {"dtype": "float32", "shape": (len(POSE_COLUMNS),), "names": POSE_COLUMNS},
    }
    for camera in sim.cameras:
        features[f"observation.images.{camera}"] = {
            "dtype": "image",
            "shape": (sim.image_size, sim.image_size, 3),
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


def _record_episode(dataset, sim: DiamondSim, actions: np.ndarray, seed: int) -> None:
    for action in actions:
        poses = encode_cube_poses(sim.cube_positions, sim.cube_rotations.as_matrix())
        dataset.add_frame({**sim.observe(), "action": action, "task": TASK, CUBE_POSE: poses})
        sim.step(action)
    if not sim.succeeded:
        raise RuntimeError(f"Demonstration replay did not finish the assembly for seed {seed}")
    dataset.save_episode()


def collect(
    root: Path,
    repo_id: str,
    group: str,
    episodes: int,
    candidates: range,
    workers: int = 1,
    *,
    domain: str = "grid",
    cameras: tuple[str, ...] = CAMERAS,
    image_size: int = IMAGE_SIZE,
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
    with DiamondSim(image_size, cameras=cameras) as sim:
        requests = _balanced_requests(remaining, candidates)
        for result in _plan_candidates(sim, requests, workers, domain=domain):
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
            dataset = _create_dataset(root, repo_id, sim)
            for seed, name, actions, _ in plans:
                sim.reset(seed, name, domain=domain)
                _record_episode(dataset, sim, actions, seed)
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
                            "cameras": list(sim.cameras),
                            "image_size": sim.image_size,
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


def rerender(
    source: Path,
    root: Path,
    repo_id: str,
    episodes: int | None = None,
    *,
    cameras: tuple[str, ...] = OPTIMIZED_CAMERAS,
    image_size: int = IMAGE_SIZE,
) -> None:
    """Replay a diamond collect dataset and record synchronized observations at new views."""
    import pyarrow.parquet as pq

    if root.exists():
        raise ValueError(f"Output dataset already exists at {root}")
    metadata = json.loads((source / "meta/info.json").read_text())
    manifest = json.loads((source / "generation.json").read_text())
    rows = manifest["episodes"]
    if metadata["fps"] != FPS or metadata["features"]["action"]["names"] != list(JOINTS):
        raise ValueError(f"Source dataset must use the simulator joint targets at {FPS} Hz")
    if not rows or len(rows) != metadata["total_episodes"]:
        raise ValueError("Source generation.json must describe every dataset episode")
    count = len(rows) if episodes is None else episodes
    if not 0 < count <= len(rows):
        raise ValueError(f"Choose between 1 and {len(rows)} episodes to replay")

    rows = rows[:count]
    lengths = [row["steps"] for row in rows]
    table = pq.read_table(
        source / "data",
        columns=["episode_index", "frame_index", "action"],
        filters=[("episode_index", "<", count)],
    ).sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    if not (
        np.array_equal(table["episode_index"].to_numpy(), np.repeat(np.arange(count), lengths))
        and np.array_equal(
            table["frame_index"].to_numpy(), np.concatenate([np.arange(n) for n in lengths])
        )
    ):
        raise ValueError("Recorded frame indices do not match generation.json")
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    episode_actions = np.split(actions, np.cumsum(lengths)[:-1])

    source_domain = manifest.get("domain", "grid")
    root.parent.mkdir(parents=True, exist_ok=True)
    with (
        DiamondSim(image_size, cameras=cameras) as sim,
        TemporaryDirectory(dir=root.parent, prefix=".diamond-rerender-") as temporary,
    ):
        target = Path(temporary) / "dataset"
        dataset = _create_dataset(target, repo_id, sim)
        accepted = []
        rejected = []
        try:
            for row, commands in zip(rows, episode_actions, strict=True):
                seed, group = row["seed"], row["group"]
                domain = row.get("domain", source_domain)
                sim.reset(seed, group, domain=domain)
                for action in commands:
                    sim.step(action)
                if not sim.succeeded:
                    rejected.append({**row, "domain": domain})
                    print(f"skipped {domain} seed {seed}, replay did not assemble", flush=True)
                    continue
                sim.reset(seed, group, domain=domain)
                _record_episode(dataset, sim, commands, seed)
                accepted.append({**row, "domain": domain, "arm_profile": sim.layout.arm_profile})
                print(f"rerendered {len(accepted)}/{count}, {domain}, seed {seed}", flush=True)
        finally:
            dataset.finalize()
        if not accepted:
            raise RuntimeError("None of the source episodes finished the assembly on replay")
        (target / "generation.json").write_text(
            json.dumps(
                {
                    "source": str(source.resolve()),
                    "domain": source_domain,
                    "cameras": list(sim.cameras),
                    "image_size": sim.image_size,
                    "episodes": accepted,
                    "replay_failures": rejected,
                },
                indent=2,
            )
            + "\n"
        )
        target.rename(root)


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
) -> tuple[Callable[[Observation], np.ndarray], Callable[[], None], int]:
    return _single_policy(*_load_act(checkpoint, device))


def _single_policy(policy, preprocess, postprocess):
    import torch

    @torch.inference_mode()
    def act(observation: Observation) -> np.ndarray:
        data = {}
        for key, value in observation.items():
            tensor = torch.from_numpy(value)
            if key.startswith("observation.images."):
                tensor = tensor.permute(2, 0, 1).float().div_(255)
            data[key] = tensor
        action = postprocess(policy.select_action(preprocess(data)))
        return action.squeeze(0).cpu().numpy()

    config = policy.config
    observation_period = config.n_action_steps if config.temporal_ensemble_coeff is None else 1
    return act, policy.reset, observation_period


def _batch_policy(policy, preprocess, postprocess, slots: int):
    import torch
    from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

    config = policy.config
    coefficient = config.temporal_ensemble_coeff
    ensembles = (
        [ACTTemporalEnsembler(coefficient, config.chunk_size) for _ in range(slots)]
        if coefficient is not None
        else []
    )

    def reset_slot(slot: int) -> None:
        if ensembles:
            ensembles[slot].reset()

    @torch.inference_mode()
    def predict(observations: list[Observation], active_slots: list[int]) -> np.ndarray:
        batch = {}
        for key in observations[0]:
            tensor = torch.from_numpy(np.stack([observation[key] for observation in observations]))
            if key.startswith("observation.images."):
                tensor = tensor.permute(0, 3, 1, 2).float().div_(255)
            batch[key] = tensor
        chunks = policy.predict_action_chunk(preprocess(batch))
        if ensembles:
            actions = [
                ensembles[slot].update(chunk.unsqueeze(0))
                for slot, chunk in zip(active_slots, chunks, strict=True)
            ]
            commands = torch.cat(actions).unsqueeze(1)
        else:
            commands = chunks[:, : config.n_action_steps]
        return postprocess(commands.flatten(0, 1)).reshape(commands.shape).cpu().numpy()

    return predict, reset_slot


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


def _evaluate_single(
    actor, sim: DiamondSim, requests: list[tuple[int, str]], limit: int, domain: str
) -> Iterator[dict]:
    act, reset_policy, observation_period = _single_policy(*actor)
    for seed, name in requests:
        sim.reset(seed, name, domain=domain)
        reset_policy()
        observation = sim.observe()
        for step in range(limit):
            # LeRobot ACT consumes its queued actions between consecutive observations.
            if step and step % observation_period == 0:
                observation = sim.observe()
            success = sim.step(act(observation))
            if success:
                break
        yield _episode_result(sim, seed, name, success, step + 1)


@dataclass
class _Rollout:
    sim: DiamondSim
    seed: int
    group: str
    steps: int = 0

    def run_chunk(self, actions: np.ndarray, limit: int) -> dict | None:
        for action in actions[: limit - self.steps]:
            success = self.sim.step(action)
            self.steps += 1
            if success or self.steps == limit:
                return _episode_result(self.sim, self.seed, self.group, success, self.steps)
        return None


def _evaluate_batch(
    actor,
    first: DiamondSim,
    requests: list[tuple[int, str]],
    limit: int,
    batch_size: int,
    domain: str,
) -> Iterator[dict]:
    size = min(batch_size, len(requests))
    predict, reset_slot = _batch_policy(*actor, slots=size)
    # MuJoCo keeps simulation state in MjData. The model is read-only during rollout.
    sims = [
        first,
        *(
            DiamondSim(first.image_size, model=first.model, cameras=first.cameras)
            for _ in range(size - 1)
        ),
    ]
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
            active[slot] = _Rollout(sim, seed, name)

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
            observations = [rollout.sim.observe(renderer=renderer) for rollout in rollouts]
            chunks = predict(observations, slots)
            completed = list(
                pool.map(lambda rollout, chunk: rollout.run_chunk(chunk, limit), rollouts, chunks)
            )
            for slot, result in zip(slots, completed, strict=True):
                if result is not None:
                    yield result
                    refill(slot)


def _observation_setup(config) -> tuple[tuple[str, ...], int]:
    images = config.image_features
    if not images:
        return CAMERAS, IMAGE_SIZE
    prefix = "observation.images."
    if any(not key.startswith(prefix) for key in images):
        raise ValueError(f"ACT camera features must start with {prefix}")
    shapes = {tuple(feature.shape) for feature in images.values()}
    if len(shapes) != 1:
        raise ValueError("All ACT camera inputs must have the same RGB shape")
    shape = shapes.pop()
    if len(shape) != 3 or shape[0] != 3 or shape[1] != shape[2]:
        raise ValueError(f"Expected square ACT camera inputs in CHW format, got {shape}")
    return tuple(key.removeprefix(prefix) for key in images), shape[1]


def evaluate(
    checkpoint: str,
    device: str,
    group: str,
    candidates: range,
    limit: int,
    batch_size: int = 1,
    *,
    domain: str = "grid",
) -> dict:
    if batch_size < 1 or limit < 1 or not candidates:
        raise ValueError("Episodes, step limit and batch size must be positive")
    groups = FACE_NAMES if group == "mixed" else (group,)
    requests = list(zip(candidates, cycle(groups), strict=False))
    actor = _load_act(checkpoint, device)
    cameras, image_size = _observation_setup(actor[0].config)
    by_seed = {}
    with DiamondSim(image_size, cameras=cameras) as sim:
        rollouts = (
            _evaluate_single(actor, sim, requests, limit, domain)
            if batch_size == 1
            else _evaluate_batch(actor, sim, requests, limit, batch_size, domain)
        )
        for result in rollouts:
            seed, name, steps = result["seed"], result["group"], result["steps"]
            status = "success" if result["success"] else "failure"
            print(f"{seed} {domain} {name} {status} {steps}", flush=True)
            by_seed[seed] = result
    results = [by_seed[seed] for seed in candidates]
    return {
        "checkpoint": checkpoint,
        "domain": domain,
        "cameras": list(cameras),
        "image_size": image_size,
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
