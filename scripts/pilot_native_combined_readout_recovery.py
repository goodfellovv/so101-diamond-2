"""Pair two existing role-disjoint B1 adapters without changing either motion rule."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pilot_native_recovery_second_row as recovery
import pilot_native_retained_readout as retained
from native_held_release import write_json

OFFSETS = {"grid": 968900, "continuous": 978900}
PARENT_RESULTS = {
    "early_place": "92c90a712d29a4b90eb112720f079a595c976332a21fccee43b662e5b53dd736",
    "recovery_row": "70751966642cafd584a6a2b3aece86a63db534dd0d6cfe1447b3c507b0fdda09",
}


def roster(args):
    combined = retained.roster(args, OFFSETS)
    previous = (retained.roster(args), recovery.roster(args.prior_seeds, args.recovery_proof))
    used = {seed for proof in previous for rows in proof["domains"].values() for seed in rows}
    chosen = {seed for rows in combined["domains"].values() for seed in rows}
    if chosen & used:
        raise ValueError("Combined validation overlaps a parent pilot")
    return combined | dict(
        combination_source_sha256=retained._sha(Path(__file__)),
        parent_validation_summary_sha256=PARENT_RESULTS,
        recovery_proof_sha256=recovery.PROOF_SHA,
    )


class Watch(retained.Watch, recovery.RecoverySecondRow):
    """Use both existing cooperative rollout observers once per native servo tick."""


def adapter(mode, head, staged, device):
    early_place = retained.readout(mode, head, staged, device)

    def choose(rollout, actor, observation, phases, native, predict):
        if rollout.trigger is not None and rollout.receipt is None:
            # This native query has already selected Q, so the recovery attempt is ineligible.
            # Its exact receipt must see the stock Q chunk before the readout may substitute it.
            if rollout._select(native[0]) is not None:
                raise RuntimeError("Both mechanisms tried to own the same native Q query")
        return early_place(rollout, actor, observation, phases, native, predict)

    return choose


def _unchanged(a, b):
    return retained._same(
        {k: v for k, v in a.items() if k != "recovery_second_row"},
        {k: v for k, v in b.items() if k != "recovery_second_row"},
    )


def events(row, *, active):
    tape = row["repair_pilot"]["queries"]
    selected = [(entry["query_index"], "early_place", entry) for entry in row["readout"]]
    recover = row["recovery_second_row"]
    for index, _, entry in selected:
        if entry["native"] != tape[index] or tape[index]["selected"] != "q":
            raise RuntimeError("Readout receipt is unrelated to the native Q query")
    if recover is not None:
        index = recover["query_index"]
        if recover["query"] != tape[index]:
            raise RuntimeError("Recovery receipt is unrelated to the native query")
        if not recover["eligible"]:
            if "execution" in recover:
                raise RuntimeError("An ineligible recovery command was executed")
        else:
            if (
                tape[index]["selected"] != recovery.ROLE
                or recover["selected_index"] != recovery.INDEX
            ):
                raise RuntimeError("Expected the exact native recovery row")
            proposal = {
                k: v for k, v in recover.items() if k not in ("execution", "fresh_native_query")
            }
            selected.append((index, "recovery_row", proposal))
            if active:
                motion = recover["execution"]
                if motion["attempted_rows"] != 1:
                    raise RuntimeError("Recovery used more than one learned macro")
                if not motion["terminal"]:
                    fresh = recover["fresh_native_query"]
                    if (
                        fresh != tape[index + 1]
                        or fresh["tick"] != motion["end_tick"]
                        or fresh["actuators_before"] != motion["actuator_sha256"]
                    ):
                        raise RuntimeError(
                            "A stale queued recovery macro survived the intervention"
                        )
            elif "execution" in recover:
                raise RuntimeError("Shadow recovery changed a command")
    indices = [index for index, _, _ in selected]
    if len(set(indices)) != len(indices):
        raise RuntimeError("Two mechanisms claimed one query")
    return sorted(selected)


def verify(args):
    paths = args.off, args.shadow, args.active
    modes = "off", "shadow", "active"
    reports = [json.loads(path.read_bytes()) for path in paths]
    if args.report.exists() or [item["mode"] for item in reports] != list(modes):
        raise ValueError("Choose matching off/shadow/active reports and a new receipt")
    excluded = {"mode", "episodes", "overall", "groups", "arm_profiles", "staged_grasps"}
    configs = [{k: v for k, v in item.items() if k not in excluded} for item in reports]
    if configs[0] != configs[1] or configs[0] != configs[2]:
        raise ValueError("Combined pilot settings differ")
    domain = reports[0]["domain"]
    expected = reports[0]["roster"]["domains"][domain]
    if [row["seed"] for row in reports[0]["episodes"]] != expected or expected != list(
        retained.seeds("validation", OFFSETS[domain], 16)
    ):
        raise ValueError("Expected 16 sealed starts in this domain")
    counts = Counter()
    for a, b, c in zip(*(item["episodes"] for item in reports), strict=True):
        identity = ("seed", "group", "arm_profile", "domain", "reset_integration_sha256")
        if (
            not _unchanged(a, b)
            or a["readout"]
            or a["recovery_second_row"] is not None
            or any(a[key] != c[key] for key in identity)
        ):
            raise RuntimeError(f"Stock shadow parity or active reset differs at {a['seed']}")
        before, after = events(b, active=False), events(c, active=True)
        if before[:1] != after[:1]:
            raise RuntimeError(f"The first intervention boundary differs at {a['seed']}")
        if after:
            index, source, _ = after[0]
            if (
                a["repair_pilot"]["queries"][: index + 1]
                != c["repair_pilot"]["queries"][: index + 1]
            ):
                raise RuntimeError(f"The active run changed the native prefix at {a['seed']}")
            counts[f"first_{source}"] += 1
        elif not _unchanged(a, c):
            raise RuntimeError(f"An unchanged active episode diverged at {a['seed']}")
        if c["recovery_second_row"] is not None:
            counts["recovery_triggered"] += 1
        counts["shadow_early_place_episodes"] += bool(b["readout"])
        counts["shadow_recovery_eligible"] += bool(
            b["recovery_second_row"] and b["recovery_second_row"]["eligible"]
        )
        if motion := (c["recovery_second_row"] or {}).get("execution"):
            counts["recovery_attempted"] += 1
            counts["recovery_rejected"] += motion["rejected"]
            counts["recovery_interrupted"] += motion["native_interrupted"]
            counts["recovery_accepted"] += (
                not motion["rejected"]
                and not motion["native_interrupted"]
                and motion["servo_ticks"] > 0
            )
            counts["both_intervened"] += bool(c["readout"])
        counts.update(
            episodes=1,
            off_shadow_exact=1,
            early_place_episodes=int(bool(c["readout"])),
            early_place_queries=len(c["readout"]),
            gains=int(c["success"] and not a["success"]),
            losses=int(a["success"] and not c["success"]),
        )
        for label, row in (("stock", a), ("active", c)):
            counts[f"{label}_strict"] += row["success"]
            counts[f"{label}_lifts"] += row["cubes_lifted"]
            counts[f"{label}_four_lifts"] += row["cubes_lifted"] == 4
            counts[f"{label}_four_staged"] += row["peak_cubes_in_staging_tolerance"] == 4
            for target in row["retained_staging"]["first_retained_step_by_target_count"]:
                counts[f"{label}_retained_{target}"] += 1
    write_json(
        args.report,
        dict(
            split="validation",
            official_score_eligible=False,
            domain=domain,
            counts=dict(counts),
            report_sha256={
                mode: retained._sha(path) for mode, path in zip(modes, paths, strict=True)
            },
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    pre, run, check = (modes.add_parser(key) for key in ("preflight", "evaluate", "verify"))
    for command in (pre, run):
        for name in ("fit-seeds", "prior-seeds", "recovery-proof"):
            command.add_argument(f"--{name}", type=Path, required=True)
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
    elif args.command == "verify":
        verify(args)
    else:

        class Selected(Watch):
            pilot_mode = args.mode

        retained.evaluate(args, selector=roster, watch=Selected, adapter=adapter)


if __name__ == "__main__":
    main()
