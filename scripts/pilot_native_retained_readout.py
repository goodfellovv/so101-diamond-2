"""Evaluate the retained-stage Q readout only on confident early PLACE queries."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_retained_stage_progress import PhysicalStagingProbe
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest, _known_slots, _run_b1
from native_held_release import write_json
from pilot_native_recovery_second_row import NATIVE_ACTORS_SHA, sealed
from pilot_native_stage3_first_macro import PRIOR_SHA, _families, _raw_equal, _sha
from safetensors import safe_open

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.learning import seeds
from so101_diamond.recovery import _integration
from so101_diamond.waypoint_labels import TaskPhase

OFFSETS = {"grid": 967700, "continuous": 977700}
FIT_SHA = "764b298adaeeab9bfa9e4a14d932c3d62608ec56fbff95fa829431b1462e86b8"
HEAD_SHA = "a55630038772ce9731d6128b9e15458ba95a0f3818b6a323181ffa3ef20da85b"
MIN_PLACE_POSTERIOR = 0.75
CADENCE = 6


def roster(args, offsets=OFFSETS):
    excluded = _families(args.prior_seeds, PRIOR_SHA, 2702)
    fit = _families(args.fit_seeds, FIT_SHA, 762)
    selected = {name: list(seeds("validation", offset, 16)) for name, offset in offsets.items()}
    families = {seed % 1_000_000 for group in selected.values() for seed in group}
    if len(families) != 32 or families & (excluded | fit):
        raise ValueError("Expected independent validation families")
    return dict(
        split="validation",
        official_score_eligible=False,
        domains=selected,
        fit_sha256=FIT_SHA,
        fit_families=len(fit),
        prior_sha256=PRIOR_SHA,
        excluded_families=len(excluded),
        overlap=[],
    )


def readout(mode, head, staged, device):
    weight, bias = head

    def choose(rollout, actor, observation, phases, native, predict):
        if phases is None or phases.shape != (1, len(TaskPhase)) or not np.isfinite(phases).all():
            return native
        exp = np.exp(phases[0] - phases[0].max())
        p_place = float(exp[TaskPhase.PLACE] / exp.sum())
        if p_place < MIN_PLACE_POSTERIOR:
            return native
        rgb = torch.from_numpy(np.stack([observation[key] for key in CAMERA_KEYS]))
        rgb = rgb.permute(0, 3, 1, 2)[None].to(device)
        q = torch.from_numpy(observation[STATE])[None].to(device)
        probabilities = staged(rgb, q).softmax(-1)[0].cpu().numpy()
        occupied = _known_slots(probabilities)
        if occupied is None or len(occupied) > 2:
            return native

        policy, pre = actor
        native_head = policy.model.action_head
        if weight.shape != native_head.weight.shape or bias.shape != native_head.bias.shape:
            raise ValueError("The retained head does not match native Q")
        calls = 0

        def project(_head, values, native_out):
            nonlocal calls
            calls += 1
            return torch.nn.functional.linear(values[0], weight.to(native_out), bias.to(native_out))

        token = native_head.register_forward_hook(project)
        try:
            candidate, _, _ = predict(policy, pre, [observation], CADENCE, with_poses=True)
        finally:
            token.remove()
        if calls != 1 or candidate.shape != native.shape or not np.isfinite(candidate).all():
            raise RuntimeError("Expected a single finite native-width learned Q projection")
        query = rollout.tape[-1]
        if query["observation"] != _digest(observation) or query["chunk"] != _digest(native):
            raise RuntimeError("Learned readout did not retain the complete native Q context")
        rollout.readout_events.append(
            dict(
                query_index=len(rollout.tape) - 1,
                native=query,
                p_place=p_place,
                observed_staged=sorted(occupied),
                candidate_sha256=_digest(candidate),
                changed=not np.array_equal(candidate, native),
            )
        )
        return candidate if mode == "active" else native

    return choose


class Watch(PhysicalStagingProbe):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.readout_events = []
        self.reset_integration = _digest(_integration(self.sim))

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result.update(
                readout=self.readout_events,
                reset_integration_sha256=self.reset_integration,
                final_integration_sha256=_digest(_integration(self.sim)),
            )
        return result


def evaluate(args, *, selector=roster, watch=Watch, adapter=readout):
    if args.report.exists():
        raise ValueError("Choose a new report path")
    cohort = selector(args)
    archive = sealed(args.native_actors, NATIVE_ACTORS_SHA)
    observers = dict(
        carried_yaw=args.carried_yaw,
        staged_slots=args.staged_slots,
        slot_feasibility=args.slot_feasibility,
    )
    for role in ("q", "compression", "recovery", "final-correction", *observers):
        for name, expected in archive["actors"][role]["files"].items():
            path = observers[role] if role in observers else args.bundle / role / name
            if _sha(path) != expected:
                raise ValueError(f"Frozen native actor or observer differs at {path}")
    if _sha(args.head) != HEAD_SHA:
        raise ValueError("Expected the sealed step-024000 retained-stage checkpoint")
    factory, _ = load_adjustment(
        args.carried_yaw,
        args.device,
        compensate=True,
        reroute_only=True,
        feasibility_path=args.slot_feasibility,
        staged_path=args.staged_slots,
    )
    choose = None
    if args.mode != "off":
        with safe_open(args.head, framework="pt", device="cpu") as file:
            head = tuple(
                file.get_tensor(f"model.action_head.{part}").to(args.device)
                for part in ("weight", "bias")
            )
        choose = adapter(args.mode, head, factory.args[-1], args.device)
    stock = argparse.Namespace(
        bundle=args.bundle,
        domain=args.domain,
        device=args.device,
        split="validation",
        seed_offset=cohort["domains"][args.domain][0] % 1_000_000,
        episodes=16,
        task="repair",
        mode="off",
        stock_compression="off",
        compress_after_stage_three=False,
        protect_staged_grasps=False,
        audit_staged_grasps=False,
        recover_after_staged_grasp=True,
    )
    report = _run_b1(stock, factory, None, None, rollout_class=watch, primary_readout=choose)
    if [row["seed"] for row in report["episodes"]] != cohort["domains"][args.domain]:
        raise RuntimeError("The runtime changed the frozen cohort")
    report.update(
        mode=args.mode,
        roster=cohort,
        candidate_sha256=HEAD_SHA,
        native_actors_sha256=NATIVE_ACTORS_SHA,
        place_posterior=MIN_PLACE_POSTERIOR,
        source_sha256=_sha(Path(__file__)),
    )
    write_json(args.report, report)


def _same(a, b):
    return _raw_equal(
        {k: v for k, v in a.items() if k != "readout"},
        {k: v for k, v in b.items() if k != "readout"},
    )


def verify(args):
    paths = args.off, args.shadow, args.active
    reports = [json.loads(path.read_bytes()) for path in paths]
    if args.report.exists() or [row["mode"] for row in reports] != ["off", "shadow", "active"]:
        raise ValueError("Expected off, shadow and active reports and an unused receipt path")
    keys = (
        "roster",
        "domain",
        "native_actors_sha256",
        "candidate_sha256",
        "source_sha256",
        "place_posterior",
        "checkpoint",
        "max_steps",
        "motions_per_query",
    )
    if any(len({json.dumps(r[k], sort_keys=True) for r in reports}) != 1 for k in keys):
        raise ValueError("The paired settings differ")
    counts = Counter()
    for a, b, c in zip(*(r["episodes"] for r in reports), strict=True):
        identity = ("seed", "group", "arm_profile", "domain", "reset_integration_sha256")
        if not _same(a, b) or a["readout"] or any(a[k] != c[k] for k in identity):
            raise RuntimeError(f"Stock shadow raw parity differs at {a['seed']}")
        native, active = a["repair_pilot"]["queries"], c["repair_pilot"]["queries"]
        if c["readout"]:
            first = c["readout"][0]
            index = first["query_index"]
            if (
                not b["readout"]
                or first != b["readout"][0]
                or first["native"] != active[index]
                or native[: index + 1] != active[: index + 1]
            ):
                raise RuntimeError(
                    f"The first learned choice changed the native prefix at {a['seed']}"
                )
            for event in c["readout"]:
                if (
                    event["native"] != active[event["query_index"]]
                    or event["native"]["selected"] != "q"
                ):
                    raise RuntimeError("An intervention was attributed to the wrong native query")
        elif b["readout"] or not _same(a, c):
            raise RuntimeError(f"An unmodified active episode diverged at {a['seed']}")
        counts.update(
            episodes=1,
            off_shadow_exact=1,
            admitted=int(bool(c["readout"])),
            intervention_queries=len(c["readout"]),
            gains=int(c["success"] and not a["success"]),
            losses=int(a["success"] and not c["success"]),
        )
        for label, row in (("stock", a), ("active", c)):
            counts[f"{label}_strict"] += row["success"]
            counts[f"{label}_lifts"] += row["cubes_lifted"]
            counts[f"{label}_four_staged"] += row["peak_cubes_in_staging_tolerance"] == 4
            for target in row["retained_staging"]["first_retained_step_by_target_count"]:
                counts[f"{label}_retained_{target}"] += 1
    if counts["episodes"] != 16:
        raise ValueError("Expected the exact paired 16-episode domain")
    write_json(
        args.report,
        dict(
            split="validation",
            official_score_eligible=False,
            counts=dict(counts),
            source_reports_sha256=[_sha(path) for path in paths],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    pre, run, check = (modes.add_parser(key) for key in ("preflight", "evaluate", "verify"))
    for command in (pre, run):
        command.add_argument("--fit-seeds", type=Path, required=True)
        command.add_argument("--prior-seeds", type=Path, required=True)
    for name in ("bundle", "head", "report"):
        run.add_argument(name, type=Path)
    for name in ("native-actors", "carried-yaw", "staged-slots", "slot-feasibility"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    run.add_argument("--mode", choices=("off", "shadow", "active"), required=True)
    run.add_argument("--device", default="cuda")
    for name in ("off", "shadow", "active", "report"):
        check.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "preflight":
        print(json.dumps(roster(args), indent=2))
    elif args.command == "evaluate":
        evaluate(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
