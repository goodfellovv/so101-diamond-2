"""LeRobot dataset collection and closed-loop ACT evaluation."""

import json
import math
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import cycle, islice
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .cube_labels import CUBE_POSE, POSE_COLUMNS, encode_cube_poses
from .expert import Expert, ExpertFailure
from .scene import CAMERAS, JOINTS
from .sim import FACE_NAMES, FPS, IMAGE_SIZE, DiamondSim

TASK = "Assemble a 2 by 2 square of blue faces with all four yellow corners at the center."
SPLIT_START = {"train": 0, "validation": 1_000_000, "test": 2_000_000}
SPLIT_SIZE = 1_000_000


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


def _plan(sim: DiamondSim, seed: int, group: str) -> Demonstration:
    sim.reset(seed, group)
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


def _worker_plan(request: tuple[int, str]) -> Demonstration:
    assert _worker_sim is not None
    return _plan(_worker_sim, *request)


def _plan_candidates(
    sim: DiamondSim, requests: Iterator[tuple[int, str]], workers: int
) -> Iterator[Demonstration]:
    if workers == 1:
        for request in requests:
            yield _plan(sim, *request)
        return
    # Each spawned worker owns a MuJoCo model. No renderer or EGL context is shared.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn"), initializer=_start_worker
    ) as pool:
        while batch := list(islice(requests, workers * 2)):
            yield from pool.map(_worker_plan, batch)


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


def collect(
    root: Path, repo_id: str, group: str, episodes: int, candidates: range, workers: int = 1
) -> None:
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

    if workers < 1:
        raise ValueError("workers must be positive")
    quotas = _group_quotas(group, episodes)
    remaining = quotas.copy()
    attempts = dict.fromkeys(quotas, 0)
    failures: dict[str, int] = {}
    plans = []
    accepted = []
    dataset = None
    with DiamondSim() as sim:
        requests = _balanced_requests(remaining, candidates)
        for result in _plan_candidates(sim, requests, workers):
            attempts[result.group] += 1
            if result.actions is None:
                category = result.failure.split(":")[0]
                failures[category] = failures.get(category, 0) + 1
            elif remaining[result.group]:
                plans.append(result)
                remaining[result.group] -= 1
                print(
                    f"planned {len(plans)}/{episodes}, {result.group}, seed {result.seed}, "
                    f"{len(result.actions)} steps",
                    flush=True,
                )
        if not plans:
            raise RuntimeError(
                f"No successful demonstrations. Attempts {attempts}. Failures {failures}"
            )

        try:
            dataset = LeRobotDataset.create(
                repo_id=repo_id,
                root=root,
                fps=FPS,
                robot_type="so101",
                features=features,
                use_videos=False,
                image_writer_threads=2,
            )
            for seed, name, actions, _ in plans:
                sim.reset(seed, name)
                done = sim.succeeded
                for action in actions:
                    poses = encode_cube_poses(sim.cube_positions, sim.cube_rotations.as_matrix())
                    dataset.add_frame(
                        {**sim.observe(), "action": action, "task": TASK, CUBE_POSE: poses}
                    )
                    done = sim.step(action)
                if not done:
                    raise RuntimeError(f"Demonstration replay diverged for seed {seed}")
                dataset.save_episode()
                accepted.append({"seed": seed, "group": name, "steps": len(actions)})
                print(f"recorded {len(accepted)}/{episodes}, {name}, seed {seed}", flush=True)
        finally:
            if dataset is not None:
                dataset.finalize()
                (root / "generation.json").write_text(
                    json.dumps(
                        {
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


def load_policy(
    checkpoint: str,
    device: str,
) -> tuple[Callable[[dict[str, np.ndarray]], np.ndarray], Callable[[], None], int]:
    import torch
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

    @torch.inference_mode()
    def act(observation: dict[str, np.ndarray]) -> np.ndarray:
        data = {}
        for key, value in observation.items():
            tensor = torch.from_numpy(value)
            if key.startswith("observation.images."):
                tensor = tensor.permute(2, 0, 1).float().div_(255)
            data[key] = tensor
        action = postprocess(policy.select_action(preprocess(data)))
        return action.squeeze(0).cpu().numpy()

    observation_period = config.n_action_steps if config.temporal_ensemble_coeff is None else 1
    return act, policy.reset, observation_period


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


def evaluate(checkpoint: str, device: str, group: str, candidates: range, limit: int) -> dict:
    act, reset_policy, observation_period = load_policy(checkpoint, device)
    groups = FACE_NAMES if group == "mixed" else (group,)
    results = []
    with DiamondSim() as sim:
        for index, seed in enumerate(candidates):
            name = groups[index % len(groups)]
            sim.reset(seed, name)
            reset_policy()
            observation = sim.observe()
            for step in range(limit):
                # LeRobot ACT consumes its queued actions between consecutive observations.
                if step and step % observation_period == 0:
                    observation = sim.observe()
                success = sim.step(act(observation))
                if success:
                    break
            results.append({"seed": seed, "group": name, "success": success, "steps": step + 1})
            print(f"{seed} {name} {'success' if success else 'failure'} {step + 1}", flush=True)
    return {
        "checkpoint": checkpoint,
        "max_steps": limit,
        "overall": _summary(sum(ep["success"] for ep in results), len(results)),
        "groups": {
            name: _summary(sum(ep["success"] for ep in selected), len(selected))
            for name in groups
            if (selected := [ep for ep in results if ep["group"] == name])
        },
        "episodes": results,
    }
