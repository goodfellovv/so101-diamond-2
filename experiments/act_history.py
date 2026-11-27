"""Paired direct ACT pilot with one second of joint and command history."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import batched
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from first_grasp import (  # noqa: E402
    CAMERAS,
    FULL_LIMIT,
    IMAGE_SIZE,
    LIFT_LIMIT,
    FirstLift,
    load_actor,
    paired,
    reset,
    roster,
    write_json,
)
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: E402
from lerobot.policies.act.processor_act import make_act_pre_post_processors  # noqa: E402
from lerobot.processor import NormalizerProcessorStep  # noqa: E402
from torch.nn.functional import pad  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402
from train_first_grasp import (  # noqa: E402
    STEPS,
    SUPPLEMENT_PER_BATCH,
    TRAIN_SEED,
    batches,
    fit,
    open_dataset,
)

from so101_diamond.joint_history import (  # noqa: E402
    HISTORY_WIDTH,
    JOINT_COUNT,
    LAGS,
    JointHistory,
    recorded_histories,
)
from so101_diamond.learning import _batch_policy, _load_act, _Rollout, _summary  # noqa: E402
from so101_diamond.sim import PLACEMENT_DOMAINS, DiamondSim  # noqa: E402

STATE = "observation.state"
ACTION = "action"
TEST_START = {"grid": 2_550_000, "continuous": 2_650_000}
STATE_PROJECTIONS = (
    "model.encoder_robot_state_input_proj.weight",
    "model.vae_encoder_robot_state_input_proj.weight",
)


def stats_from(preprocess):
    return next(
        step.stats for step in preprocess.steps if isinstance(step, NormalizerProcessorStep)
    )


def neutral_pair(preprocess):
    mean = stats_from(preprocess)[STATE]["mean"]
    return np.asarray(mean[JOINT_COUNT : JOINT_COUNT * 3], dtype=np.float32)


def with_history_inputs(actor, device):
    base, preprocess, _ = actor
    config = deepcopy(base.config)
    config.input_features[STATE].shape = (JOINT_COUNT + HISTORY_WIDTH,)
    policy = ACTPolicy(config).to(device)
    weights = base.state_dict()
    for name in STATE_PROJECTIONS:
        weights[name] = pad(weights[name], (0, HISTORY_WIDTH))
    policy.load_state_dict(weights, strict=True)
    stats = deepcopy(stats_from(preprocess))
    for name, state in stats[STATE].items():
        if np.shape(state) == (JOINT_COUNT,):
            action = stats[ACTION][name]
            stats[STATE][name] = np.concatenate((state, *([state, action] * len(LAGS))))
    pre, post = make_act_pre_post_processors(config, dataset_stats=stats)
    return policy, pre, post


def dataset_histories(root, frames, neutral):
    import pyarrow.parquet as pq

    files = sorted((root / "data").glob("chunk-*/*.parquet"))
    table = pq.read_table(files, columns=[STATE, ACTION, "index", "frame_index"]).slice(0, frames)
    index = table["index"].to_numpy()
    if not np.array_equal(index, np.arange(frames)):
        raise ValueError("Expected consecutive frame indices in the ordinary demonstrations")
    joints = table[STATE].combine_chunks().flatten().to_numpy().reshape(frames, JOINT_COUNT)
    commands = table[ACTION].combine_chunks().flatten().to_numpy().reshape(frames, JOINT_COUNT)
    with DiamondSim() as sim:
        commands = np.clip(commands, sim.limits[:, 0], sim.limits[:, 1]).astype(np.float32)
    pairs = np.concatenate((joints, commands), axis=1)
    return recorded_histories(pairs, table["frame_index"].to_numpy(), neutral)


class HistoryDataset(Dataset):
    def __init__(self, dataset, histories):
        self.dataset = dataset
        self.meta = dataset.meta
        self.histories = histories

    def __getitem__(self, index):
        row = self.dataset[index]
        row[STATE] = torch.cat((row[STATE], torch.from_numpy(self.histories[index])))
        return row

    def __len__(self):
        return len(self.histories)


def train(args):
    if args.steps < 1:
        raise ValueError("Training requires at least one update")
    torch.manual_seed(TRAIN_SEED)
    actor = with_history_inputs(load_actor(args.checkpoint, args.device), args.device)
    dataset = open_dataset(args.dataset, args.video_backend)
    manifest = json.loads((args.dataset / "pairs.json").read_text())
    common, extra = manifest["common_frames"], manifest["supplemental_frames"]
    frames = common + extra
    if len(dataset) != common + 2 * extra or min(common, extra) <= 0:
        raise ValueError("Dataset does not match the paired frame manifest")
    end = dataset.meta.episodes[manifest["common_episodes"] + len(manifest["pairs"]) - 1]
    if end["dataset_to_index"] != frames:
        raise ValueError("Expected the ordinary prefixes immediately after the common episodes")
    neutral = neutral_pair(actor[1])
    if args.variant == "history":
        histories = dataset_histories(args.dataset, frames, neutral)
    else:
        histories = np.tile(neutral, (frames, len(LAGS)))
    fit(
        args,
        actor,
        HistoryDataset(dataset, histories),
        batches(common, extra, "control", args.steps),
        history_lags_ticks=list(LAGS),
        base_frames=common,
        ordinary_prefix_frames=extra,
        supplemental_windows_per_batch=SUPPLEMENT_PER_BATCH,
    )


class HistorySim(DiamondSim):
    def __init__(self, *args, neutral, use_history, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = JointHistory(neutral)
        self.empty = self.history.observation()
        self.use_history = use_history

    def reset(self, seed, group="mixed", *, domain="grid"):
        super().reset(seed, group, domain=domain)
        self.history.clear()

    def observe(self, *, renderer=None):
        obs = super().observe(renderer=renderer)
        history = self.history.observation() if self.use_history else self.empty
        obs[STATE] = np.concatenate((obs[STATE], history))
        return obs

    def step(self, action):
        if not self.use_history:
            return super().step(action)
        measured = self.state
        success = super().step(action)
        self.history.append(measured, self.data.ctrl[self.actions])
        return success


def rollouts(actor, cases, slots, *, use_history, full):
    slots = min(slots, len(cases))
    predict, _ = _batch_policy(*actor, slots=slots)
    params = dict(cameras=CAMERAS, neutral=neutral_pair(actor[1]), use_history=use_history)
    first = HistorySim(IMAGE_SIZE, **params)
    sims = [first, *(HistorySim(IMAGE_SIZE, model=first.model, **params) for _ in range(slots - 1))]

    def start(sim, case):
        if full:
            reset(sim, case)
            return _Rollout(sim, case["seed"], case["group"])
        return FirstLift(sim, case, collect=False)

    def advance(episode, actions):
        if full:
            return episode.run_chunk(actions, FULL_LIMIT)
        return episode.result() if episode.run_chunk(actions) else None

    with (
        mujoco.Renderer(first.model, IMAGE_SIZE, IMAGE_SIZE) as renderer,
        ThreadPoolExecutor(max_workers=slots) as pool,
    ):
        for cases_batch in batched(cases, slots):
            active = {i: start(sims[i], case) for i, case in enumerate(cases_batch)}
            while active:
                order = list(active)
                episodes = list(active.values())
                observations = [ep.sim.observe(renderer=renderer) for ep in episodes]
                commands = predict(observations, order)
                for slot, row in zip(order, pool.map(advance, episodes, commands), strict=True):
                    if row is not None:
                        yield row
                        del active[slot]


def evaluate(args):
    cases = json.loads(args.roster.read_text())["cases"]
    training = json.loads((args.checkpoint / "training.json").read_text())
    actor = _load_act(str(args.checkpoint), args.device)
    variant = training["variant"]
    if (
        training["history_lags_ticks"] != list(LAGS)
        or variant not in ("control", "history")
        or tuple(actor[0].config.input_features[STATE].shape) != (JOINT_COUNT + HISTORY_WIDTH,)
        or neutral_pair(actor[1]).shape != (2 * JOINT_COUNT,)
    ):
        raise ValueError("Checkpoint history format differs from this experiment")
    rows = []
    for result in rollouts(
        actor, cases, args.batch_size, use_history=variant == "history", full=args.full
    ):
        rows.append(result)
        print(json.dumps(result), flush=True)
    rows.sort(key=lambda row: (row["domain"], row["seed"]))
    write_json(
        args.output,
        dict(
            variant=variant,
            limit=FULL_LIMIT if args.full else LIFT_LIMIT,
            overall=_summary(sum(row["success"] for row in rows), len(rows)),
            episodes=rows,
        ),
    )


def compare(args):
    control, history = (
        json.loads(path.read_text())["episodes"] for path in (args.control, args.history)
    )

    def comparison(a, b):
        result = paired(a, b)
        result["history"] = result.pop("dagger")
        return result

    result = comparison(control, history)
    result["by_domain"] = {
        domain: comparison(
            [row for row in control if row["domain"] == domain],
            [row for row in history if row["domain"] == domain],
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
                history_lags_ticks=LAGS,
                lift_limit=LIFT_LIMIT,
                full_limit=FULL_LIMIT,
                cases=roster(TEST_START, 32),
            ),
        )
    )
    training = commands.add_parser("train")
    training.add_argument("variant", choices=("control", "history"))
    for name in ("checkpoint", "dataset", "output"):
        training.add_argument(name, type=Path)
    training.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    training.add_argument("--steps", type=int, default=STEPS)
    training.add_argument("--workers", type=int, default=5)
    training.add_argument("--video-backend", default="torchcodec", choices=("torchcodec", "pyav"))
    training.set_defaults(run=train)
    evaluating = commands.add_parser("evaluate")
    for name in ("checkpoint", "roster", "output"):
        evaluating.add_argument(name, type=Path)
    evaluating.add_argument("--device", default="cuda")
    evaluating.add_argument("--batch-size", type=int, default=16)
    evaluating.add_argument("--full", action="store_true")
    evaluating.set_defaults(run=evaluate)
    compare_parser = commands.add_parser("compare")
    for name in ("control", "history", "output"):
        compare_parser.add_argument(name, type=Path)
    compare_parser.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
