"""Identify the contact and issuing macro at eight previously sealed post-seat events."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_native_release_yaw import (
    LOSS_TICKS,
    REPORT_SHA,
    AuditedQ,
    ReleaseAudit,
    _identity,
    _rerun,
    _understaged,
)
from audit_paired_native_success import EPISODES, OFFSETS, _digest_file, _read_gate_reports
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json

PRIOR_SHA = {
    "grid": "39ac5286f605024f639531e2dfe71e5fd58dfa831c5603394b4a4a41446603e5",
    "continuous": "fdef5d63135958e8883aaca8772fcce49313f56b519c47bfd1003e23da3d8976",
}
TARGETS = {
    "grid": {886000: (509,), 886015: (466,)},
    "continuous": {
        887015: (2874,),
        887020: (878, 1320),
        887024: (460,),
        887033: (749,),
        887039: (576,),
    },
}
EVENT_FIELDS = (
    "issued_open_tick",
    "issued_slot",
    "raw_intended_slot",
    "cube",
    "protected",
    "settling",
    "prior_contact_tick",
    "prior_loss",
    "projected_class",
    "followup_finished",
)


def target_events(path, domain):
    if _digest_file(path) != PRIOR_SHA[domain]:
        raise ValueError("Expected the exact original yaw-audit failure report")
    archive = json.loads(path.read_bytes())
    if (
        archive["split"] != "train"
        or archive["official_score_eligible"]
        or archive["domain"] != domain
    ):
        raise ValueError("Expected sealed train-only events from the requested domain")
    expected = {
        c["seed"]: {
            e["issued_open_tick"]: e
            for e in c["events"]
            if e["issued_open_tick"] in TARGETS[domain][c["seed"]]
        }
        for c in archive["cases"]
        if c["seed"] in TARGETS[domain]
    }
    if {seed: tuple(sorted(events)) for seed, events in expected.items()} != TARGETS[domain]:
        raise ValueError("Fixed episode or release is absent from the sealed report")
    for seed, events in expected.items():
        for event in events.values():
            if not (
                len(event["protected"]) in (2, 3)
                and event["settling"]["tick"]
                < event["prior_contact_tick"]
                <= event["prior_loss"]["tick"]
            ):
                raise ValueError(f"Not a post-settlement contact/loss at seed {seed}")
    return expected


class LateContact(ReleaseAudit):
    targets = None
    issuing_macro = None

    def __init__(self, sim, row):
        super().__init__(sim, row)
        self.expected = self.targets[row["seed"]]
        self.frames = {opened: {} for opened in self.expected}
        self.bodies = {body: cube for cube, body in enumerate(sim.cubes)}
        self.table = sim.model.geom("table").id

    def _contact_pairs(self, event):
        model = self.sim.model
        prior_cubes = {cube: int(slot) for slot, cube in event["protected"].items()}
        pairs = {}
        for contact in self.sim.data.contact:
            geoms = int(contact.geom1), int(contact.geom2)
            for geom, other in (geoms, geoms[::-1]):
                cube = self.bodies.get(int(model.geom_bodyid[geom]))
                if cube not in prior_cubes:
                    continue
                body = int(model.geom_bodyid[other])
                counterpart = self.bodies.get(body)
                if other == self.table:
                    kind = "table_support"
                elif counterpart is not None:
                    kind = "released_cube" if counterpart == event["cube"] else "other_cube"
                else:
                    kind = "robot" if body != 0 else "world_other"
                pairs[(cube, geom, other)] = dict(
                    protected_slot=prior_cubes[cube],
                    protected_cube=cube,
                    kind=kind,
                    protected_geom_id=geom,
                    counterpart_geom_id=other,
                    counterpart_geom=model.geom(other).name,
                    counterpart_body=model.body(body).name,
                    counterpart_cube=counterpart,
                    separation_m=float(contact.dist),
                )
        return [pairs[key] for key in sorted(pairs)]

    def _settle(self, tick):
        event = self.pending["event"]
        super()._settle(tick)
        opened = event["issued_open_tick"]
        if opened not in self.expected:
            return
        old = self.expected[opened]
        seat = old["settling"]["tick"]
        contact = old["prior_contact_tick"]
        loss = old["prior_loss"]["tick"]
        if tick == seat or contact - 1 <= tick < loss + LOSS_TICKS:
            self.frames[opened][tick] = dict(
                tick=tick,
                issuing_macro=self.issuing_macro,
                measured_q_rad=self.sim.state.tolist(),
                measured_pinch_m=self.wrist.tolist(),
                contact_pairs=self._contact_pairs(event),
            )

    def report(self):
        report = super().report()
        records = []
        for opened, trace in self.frames.items():
            event = next((e for e in self.events if e["issued_open_tick"] == opened), None)
            if event is None:
                raise ValueError(f"No observed release at {self.identity['seed']}:{opened}")
            observed = {key: event[key] for key in EVENT_FIELDS}
            expected = {key: self.expected[opened][key] for key in EVENT_FIELDS}
            if json.loads(json.dumps(observed)) != expected:
                raise ValueError(
                    f"Sealed stage/contact/loss mismatch at {self.identity['seed']}:{opened}"
                )
            seat = event["settling"]["tick"]
            contact = event["prior_contact_tick"]
            loss = event["prior_loss"]["tick"]
            if not all(tick in trace for tick in (seat, contact, loss, loss + LOSS_TICKS - 1)):
                raise ValueError(
                    f"Missing passive contact evidence at {self.identity['seed']}:{opened}"
                )
            first = trace[contact]
            prior_kinds = {pair["kind"] for pair in first["contact_pairs"]}
            if not prior_kinds & {"robot", "released_cube", "other_cube"}:
                raise ValueError("First protected-body contact does not reproduce the sealed label")
            issuing = first["issuing_macro"]
            lost_cubes = {cube for _, cube in event["prior_loss"]["assignments"]}
            linked = {
                pair["kind"]
                for tick in range(contact, loss + 1)
                for pair in trace[tick]["contact_pairs"]
                if pair["protected_cube"] in lost_cubes and pair["kind"] != "table_support"
            }
            records.append(
                observed
                | dict(
                    seat_to_contact_ticks=contact - seat,
                    contact_to_loss_ticks=loss - contact,
                    first_contact_kinds=sorted(prior_kinds - {"table_support"}),
                    loss_assignment_contact_kinds=sorted(linked),
                    first_contact_query_age_at_seat=None
                    if issuing is None
                    else seat - issuing["query_tick"],
                    first_contact_macro_age_at_seat=None
                    if issuing is None
                    else seat - issuing["macro_start_tick"],
                    frames=list(trace.values()),
                )
            )
        report["contact_events"] = records
        return report


class ContactRollout(AuditedQ):
    def run_motion(self, prediction):
        query = self.tape[-1]
        self.release_audit.issuing_macro = dict(
            query_tick=query["tick"],
            query_index=len(self.tape) - 1,
            role=query["selected"],
            query_observation_sha256=query["observation"],
            raw_chunk_sha256=query["chunk"],
            actuator_prefix_at_query_sha256=query["actuators_before"],
            macro_start_tick=self.steps,
            macro_index=self.macros + 1,
            prediction_sha256=_digest(np.asarray(prediction)),
        )
        try:
            return super().run_motion(prediction)
        finally:
            self.release_audit.issuing_macro = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("prior_audit", type=Path)
    parser.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--device", default="cuda")
    for role in ("carried-yaw", "slot-feasibility", "staged-slots"):
        parser.add_argument(f"--{role}-checkpoint", type=Path)
    args = parser.parse_args()
    paths = {d: args.cohort / d for d in OFFSETS}
    if any(_digest_file(p / "report.json") != REPORT_SHA[d] for d, p in paths.items()):
        parser.error("Expected the original sealed paired96 train manifests")
    report = _read_gate_reports(list(paths.values()))[args.domain]
    expected = target_events(args.prior_audit / f"{args.domain}-failure.json", args.domain)
    rows = [row for row in report["rows"] if row["seed"] in expected]
    if len(rows) != len(expected) or not all(_understaged(row) for row in rows):
        parser.error("The target events are not from the original under-staged Q failure cohort")
    metadata = dict(
        split="train",
        official_score_eligible=False,
        domain=args.domain,
        objective="passive_post_settlement_contact_counterpart_and_issue_timing",
        prior_audit_sha256=PRIOR_SHA[args.domain],
        paired_cohort_sha256=REPORT_SHA[args.domain],
        observer_sha256=_digest_file(Path(__file__)),
        families=len(rows),
        events=sum(map(len, expected.values())),
        action_changes=False,
    )
    if args.preflight:
        print(json.dumps(metadata | {"seed_and_issued_open_ticks": TARGETS[args.domain]}, indent=2))
        return
    required = (
        args.report,
        args.bundle,
        args.carried_yaw_checkpoint,
        args.slot_feasibility_checkpoint,
        args.staged_slots_checkpoint,
    )
    if not all(required) or args.report.exists():
        parser.error("Supply the exact frozen actors and an unused report path")
    vars(args).update(
        split="train",
        seed_offset=OFFSETS[args.domain],
        episodes=EPISODES,
        mode="off",
        task="repair",
        stock_compression="off",
        compress_after_stage_three=False,
        protect_staged_grasps=False,
        audit_staged_grasps=False,
        recover_after_staged_grasp=True,
    )

    class Observer(LateContact):
        targets = expected

    class Rollout(ContactRollout):
        audit_type = Observer

    results, summary = [], Counter()
    for row, audit in _rerun(args, rows, report["actors"], rollout_class=Rollout):
        events = audit["contact_events"]
        for event in events:
            age = event["first_contact_query_age_at_seat"]
            state = (
                "query_unobserved"
                if age is None
                else "pre_seat_query"
                if age > 0
                else "at_or_after_seat_query"
            )
            kinds = "+".join(event["first_contact_kinds"])
            summary[f"{state}/{kinds}"] += 1
        results.append(
            _identity(row)
            | dict(
                actuator_sha256=audit["actuator_sha256"],
                reset_integration_sha256=audit["reset_sha256"],
                reset_observation_sha256=audit["reset_observation_sha256"],
                events=events,
            )
        )
    if len(results) != len(rows) or sum(summary.values()) != metadata["events"]:
        raise ValueError("Missing sealed replay families or contact events")
    write_json(
        args.report, metadata | dict(sealed_parity=True, counts=dict(summary), cases=results)
    )


if __name__ == "__main__":
    main()
