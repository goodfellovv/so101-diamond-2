"""Commands for inspecting the scene, recording examples and evaluating ACT."""

import argparse
import json
import os
from ctypes.util import find_library
from pathlib import Path

# MuJoCo chooses its context backend at import time.
if not os.getenv("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl" if find_library("EGL") else "osmesa")


def _positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _preview(output: Path, seed: int | None) -> None:
    import mujoco
    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation

    from .scene import CUBE_COUNT, GOAL_XY, GOAL_YAW, HALF_CUBE
    from .sim import HOME, DiamondSim, Layout

    with DiamondSim(640) as sim, mujoco.Renderer(sim.model, 640, 640) as renderer:
        if seed is None:
            arm = HOME.copy()
            arm[0] = 1.35
            goal = np.column_stack((GOAL_XY, np.full(CUBE_COUNT, HALF_CUBE)))
            rotations = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1])
            sim.set_layout(Layout(arm, goal, rotations, np.zeros(CUBE_COUNT, dtype=int)))
            camera = "goal_top"
        else:
            sim.reset(seed)
            camera = "overhead"
        renderer.update_scene(sim.data, camera=camera)
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(renderer.render()).save(output)


def main() -> None:
    from .learning import SPLIT_START, collect, demonstrations, evaluate, seeds
    from .recovery import RECOVERY_SEED_OFFSET, collect_recovery
    from .sim import FACE_NAMES, PLACEMENT_DOMAINS, DiamondSim

    parser = argparse.ArgumentParser(prog="diamond", description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    preview = commands.add_parser("preview", help="save an RGB view of the goal or a sample start")
    preview.add_argument("output", type=Path)
    preview.add_argument("--seed", type=int)

    expert = commands.add_parser("expert", help="check contact-based demos without rendering RGB")
    record = commands.add_parser("collect", help="record successful demos into LeRobot v3")
    test = commands.add_parser("evaluate", help="evaluate a local or Hugging Face ACT checkpoint")
    recovery = commands.add_parser(
        "collect-recovery", help="record expert suffixes after missed ACT grasps"
    )

    for command in (expert, record, test, recovery):
        command.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
        offset = RECOVERY_SEED_OFFSET if command is recovery else 0
        command.add_argument("--seed-offset", type=int, default=offset)
        command.add_argument(
            "--episodes", type=_positive, default=12 if command is recovery else 30
        )
    for command in (record, test, recovery):
        command.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    expert.add_argument("--split", choices=SPLIT_START, default="validation")
    record.add_argument("root", type=Path)
    record.add_argument("--repo-id", default="local/so101-diamond-demos")
    record.add_argument("--max-attempts", type=_positive, default=600)
    record.add_argument(
        "--workers", type=_positive, default=1, help="parallel physics planning processes"
    )
    test.add_argument("checkpoint")
    test.add_argument("--split", choices=("validation", "test"), default="test")
    test.add_argument("--max-steps", type=_positive, default=2400)
    test.add_argument("--device", default="cuda")
    test.add_argument(
        "--batch-size", type=_positive, default=1, help="independent rollouts per ACT batch"
    )
    test.add_argument("--report", required=True, type=Path)
    recovery.add_argument("checkpoint")
    recovery.add_argument("root", type=Path)
    recovery.add_argument("--repo-id", default="local/so101-diamond-recovery")
    recovery.add_argument("--max-attempts", type=_positive, default=64)
    recovery.add_argument("--max-prefix-steps", type=_positive, default=300)
    recovery.add_argument("--device", default="cuda")
    args = parser.parse_args()

    try:
        if args.command == "preview":
            _preview(args.output, args.seed)
        elif args.command == "expert":
            accepted = 0
            with DiamondSim() as sim:
                candidates = seeds(args.split, args.seed_offset, args.episodes)
                for seed, actions, reason in demonstrations(sim, args.group, candidates):
                    accepted += actions is not None
                    result = f"success ({len(actions)} steps)" if actions is not None else reason
                    print(f"{seed} {sim.layout.group} {result}")
            print(f"{accepted}/{args.episodes} successful demonstrations")
        elif args.command == "collect":
            candidates = seeds("train", args.seed_offset, args.max_attempts)
            collect(
                args.root,
                args.repo_id,
                args.group,
                args.episodes,
                candidates,
                workers=args.workers,
                domain=args.domain,
            )
        elif args.command == "collect-recovery":
            collect_recovery(
                args.root,
                args.repo_id,
                args.checkpoint,
                args.device,
                args.group,
                args.episodes,
                seeds("train", args.seed_offset, args.max_attempts),
                args.max_prefix_steps,
                domain=args.domain,
            )
        else:
            candidates = seeds(args.split, args.seed_offset, args.episodes)
            report = evaluate(
                args.checkpoint,
                args.device,
                args.group,
                candidates,
                args.max_steps,
                batch_size=args.batch_size,
                domain=args.domain,
            )
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps({key: report[key] for key in ("domain", "overall", "groups")}, indent=2)
            )
    except ValueError as error:
        parser.error(str(error))
