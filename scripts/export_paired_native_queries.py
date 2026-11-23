"""Export sealed native Q observations and executed proposal prefixes from paired success tapes."""

import argparse
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from audit_paired_native_success import (
    HORIZON,
    _digest_file,
    _gate_status,
    _motion_record,
    _read_gate_reports,
)
from evaluate_seating_repair_pilot import _array_hash, _digest
from native_held_release import write_json
from scipy.optimize import linear_sum_assignment

from so101_diamond.held_orientation import CAMERA_KEYS
from so101_diamond.joint_history import HISTORY_AGES, JOINT_HISTORY, JointHistory
from so101_diamond.macro_rollout import decode_motion
from so101_diamond.motion import CartesianLine, PoseMove
from so101_diamond.motion_context import (
    HISTORY_COUNT,
    HISTORY_WIDTH,
    JOINT_TARGET_SIZE,
    MOTION_HISTORY,
    MOTION_OUTPUT_SIZE,
)
from so101_diamond.recovery import _integration, _restore
from so101_diamond.scene import JOINTS
from so101_diamond.sim import HOLD_STEPS, IMAGE_SIZE, DiamondSim

SCHEMA = "so101_paired_native_q_queries_v1"
CHUNK_SIZE = 10
ISSUED_SIZE = 6
OUTPUT_SIZE = MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE
MAX_QUERIES = 4_000
MAX_SERVO_FRAMES = 60_000
MAX_BYTES = 600_000_000
SEMANTIC_ATOL = 1e-12
SOURCE = "e7725e9fd204e8c591c5cb99e0b29dd6c99e336f"
STATE = "observation.state"
ARRAYS = {
    "rgb.npy": (np.uint8, (len(CAMERA_KEYS), IMAGE_SIZE, IMAGE_SIZE, 3)),
    "joints.npy": (np.float32, (len(JOINTS),)),
    "joint-history.npy": (np.float32, (len(HISTORY_AGES), len(JOINTS))),
    "motion-history.npy": (np.float32, (HISTORY_COUNT, HISTORY_WIDTH)),
    "proposals.npy": (np.float32, (CHUNK_SIZE, OUTPUT_SIZE)),
    "mask.npy": (np.bool_, (CHUNK_SIZE,)),
    "actor.npy": (np.uint8, ()),
}


@dataclass(frozen=True)
class Source:
    root: Path
    row: dict
    actor: int
    partition: str
    matched_seed: int | None = None

    @property
    def stem(self):
        return self.root / ("p108" if self.actor else "q") / str(self.row["seed"])

    @property
    def summary(self):
        return self.row["p108" if self.actor else "q"]

    @property
    def tape_files(self):
        return self.row["p108_tape" if self.actor else "q_tape"]

    def identity(self):
        return {key: self.row[key] for key in ("seed", "domain", "group", "arm_profile")} | dict(
            actor=self.actor,
            partition=self.partition,
            matched_seed=self.matched_seed,
        )


@dataclass(frozen=True)
class Query:
    state: dict
    observation_sha256: str
    spans: tuple[dict, ...]
    proposal: np.ndarray
    progresses: bool

    @property
    def ticks(self):
        return self.spans[-1]["stop"] - self.spans[0]["start"]


@dataclass
class Trajectory:
    source: Source
    states: list[dict]
    queries: list[Query]
    exclusions: Counter


def _select_sources(reports, folders):
    selected = []
    for domain in sorted(reports):
        root = folders[domain]
        rows = reports[domain]["rows"]
        admitted = [row for row in rows if row["admitted"]]
        controls = [row for row in rows if row["q_preservation"]]
        if len(controls) <= len(admitted):
            raise ValueError(f"Insufficient separate Q controls and holdout in {domain}")
        tie = len(controls) * len(admitted) + 1
        cost = np.array(
            [
                [
                    (
                        int(p["group"] != q["group"]) * (len(admitted) + 1)
                        + int(p["arm_profile"] != q["arm_profile"])
                    )
                    * tie
                    + rank
                    for rank, q in enumerate(controls)
                ]
                for p in admitted
            ]
        )
        target, matched = linear_sum_assignment(cost)
        for p, q in zip(target, matched, strict=True):
            a, b = admitted[p], controls[q]
            selected.append(Source(root, a, 1, "fit", b["seed"]))
            selected.append(Source(root, b, 0, "fit", a["seed"]))
        spare = [row for i, row in enumerate(controls) if i not in matched]
        selected.append(Source(root, spare[0], 0, "q_holdout"))
    return sorted(selected, key=lambda item: item.row["seed"])


def _compatible_span(span, limits):
    if span["status"] != "complete":
        return span["status"], None
    if span["recovery_counters_changed"]:
        return "controller_recovery", None
    proposal = np.asarray(span["prediction"], dtype=np.float32)
    if proposal.shape != (OUTPUT_SIZE,) or not np.isfinite(proposal).all():
        return "invalid_proposal", None
    if _digest(proposal) != span["prediction_sha256"]:
        raise ValueError(f"Proposal digest changed at actuator tick {span['start']}")
    try:
        motion = decode_motion(
            proposal[:MOTION_OUTPUT_SIZE], limits, HORIZON - span["start"], spatial=True
        )
    except ValueError:
        return "decode_failed", None
    if not isinstance(motion, (PoseMove, CartesianLine)):
        return "effective_motion_changed", None
    decoded, executed = _motion_record(motion), span["executed"]
    if (
        executed is None
        or decoded.keys() != executed.keys()
        or any(
            value != executed[key]
            if key in {"kind", "steps", "settle"}
            else not np.allclose(value, executed[key], rtol=0, atol=SEMANTIC_ATOL)
            for key, value in decoded.items()
        )
    ):
        return "effective_motion_changed", None
    steps = motion.steps if isinstance(motion, PoseMove) else 2
    if span["stop"] - span["start"] < steps + motion.settle:
        return "incomplete_duration", None
    return None, proposal


def _plan(source, limits):
    tape = json.loads(source.stem.with_suffix(".json").read_text())
    states = tape["q_query_states"]
    commands = defaultdict(list)
    for span in tape["q_command_spans"]:
        commands[span["query_index"]].append(span)
    progress = {
        row["tick"] for row in source.summary["physical_progress"] if row["selected"] == "q"
    }
    exclusions, queries = Counter(), []
    if sorted(commands.keys() - {state["query_index"] for state in states}):
        raise ValueError(f"Unmatched Q spans for {source.row['seed']}")
    for state in states:
        query_index = state["query_index"]
        receipt = tape["queries"][query_index]
        if receipt["selected"] != "q" or state["tick"] != receipt["tick"]:
            raise ValueError(f"Q query receipt differs at {source.row['seed']}:{query_index}")
        spans = commands[query_index]
        if len(spans) > ISSUED_SIZE:
            raise ValueError(f"Native Q proposal cadence changed at {source.row['seed']}")
        prefix, targets = [], []
        end = state["tick"]
        for span in spans:
            if span["start"] != end:
                exclusions["noncontiguous_command"] += 1
                break
            reason, values = _compatible_span(span, limits)
            if reason is not None:
                exclusions[reason] += 1
                break
            prefix.append(span)
            targets.append(values)
            end = span["stop"]
        if prefix:
            queries.append(
                Query(
                    state,
                    receipt["observation"],
                    tuple(prefix),
                    np.stack(targets),
                    any(span["stop"] in progress for span in prefix),
                )
            )
        else:
            exclusions["query_without_semantic_prefix"] += 1
    if not queries:
        raise ValueError(f"No eligible Q prefixes at seed {source.row['seed']}")
    return Trajectory(source, states, queries, exclusions)


def _budget(trajectories):
    # Stage gains get priority only when the complete, balanced export exceeds the hard caps.
    queries = [query for line in trajectories for query in line.queries]
    if len(queries) <= MAX_QUERIES and sum(query.ticks for query in queries) <= MAX_SERVO_FRAMES:
        return
    lanes, count, ticks = [], 0, 0
    for line in trajectories:
        prioritized = [query for query in line.queries if query.progresses] or line.queries[:1]
        kept = {query.state["query_index"] for query in prioritized}
        lanes.append((line, deque(q for q in line.queries if q.state["query_index"] not in kept)))
        ticks += sum(query.ticks for query in prioritized)
        count += len(prioritized)
        line.queries = prioritized
    if count > MAX_QUERIES or ticks > MAX_SERVO_FRAMES:
        raise ValueError("Balanced stage-gain queries exceed the hard caps")
    pending = deque(lanes)
    while pending and count < MAX_QUERIES:
        line, queue = pending.popleft()
        if not queue:
            continue
        query = queue.popleft()
        if ticks + query.ticks <= MAX_SERVO_FRAMES:
            line.queries.append(query)
            count += 1
            ticks += query.ticks
        else:
            line.exclusions["servo_export_cap"] += 1
        pending.append((line, queue))
    for line, queue in pending:
        line.exclusions["query_export_cap"] += len(queue)
    for line in trajectories:
        line.queries.sort(key=lambda query: query.state["query_index"])


def _read_controls(source):
    with np.load(source.stem.with_suffix(".npz"), allow_pickle=False) as tape:
        if set(tape.files) != {"initial", "initial_hold", "terminal", "terminal_hold", "controls"}:
            raise ValueError(f"Unexpected native tape schema at {source.stem}")
        arrays = dict(tape)
    controls = arrays["controls"]
    if controls.dtype != np.float64 or controls.shape != (source.summary["steps"], len(JOINTS)):
        raise ValueError(f"Unexpected native control dtype or length at {source.stem}")
    digest = sha256()
    for command in controls:
        _array_hash(digest, command)
    if digest.hexdigest() != source.summary["actuator_sha256"]:
        raise ValueError(f"Original native controls differ from archive receipt at {source.stem}")
    return arrays


def _query_history(sim, history, state):
    joint = np.asarray(state["measured_joints_rad"], dtype=np.float32)
    prior = np.asarray(state["joint_history_rad"], dtype=np.float32)
    motion = np.asarray(state["motion_history"], dtype=np.float32)
    if (
        not np.array_equal(sim.state, joint)
        or not np.array_equal(history.samples(), prior)
        or state["physics_sha256"] != _digest(_integration(sim))
        or state["joint_history_sha256"] != _digest(prior)
        or state["motion_history_sha256"] != _digest(motion)
        or motion.shape != (HISTORY_COUNT, HISTORY_WIDTH)
    ):
        raise ValueError(f"Native Q physical/history receipt differs at tick {state['tick']}")
    return history.observation(), motion


def _export_row(sim, line, query, joint_history, motion, data, rows):
    observation = sim.observe()
    observation.update({JOINT_HISTORY: joint_history, MOTION_HISTORY: motion})
    if _digest(observation) != query.observation_sha256:
        raise ValueError(
            f"Native Q RGB receipt differs at {line.source.row['seed']}:{query.state['tick']}"
        )
    row = len(rows)
    length = len(query.spans)
    data["rgb.npy"][row] = np.stack([observation[key] for key in CAMERA_KEYS])
    data["joints.npy"][row] = observation[STATE]
    data["joint-history.npy"][row] = joint_history
    data["motion-history.npy"][row] = motion
    data["actor.npy"][row] = line.source.actor
    data["proposals.npy"][row] = 0
    data["proposals.npy"][row, :length] = query.proposal
    data["mask.npy"][row] = np.arange(CHUNK_SIZE) < length
    rows.append(
        line.source.identity()
        | dict(
            index=row,
            query_index=query.state["query_index"],
            tick=query.state["tick"],
            observation_sha256=query.observation_sha256,
            spans=[{key: span[key] for key in ("macro", "start", "stop")} for span in query.spans],
        )
    )


def _replay(sim, line, data, rows):
    source = line.source
    row = source.row
    arrays = _read_controls(source)
    controls = arrays["controls"]
    sim.reset(row["seed"], row["group"], domain=row["domain"])
    if (
        sim.layout.arm_profile != row["arm_profile"]
        or not np.array_equal(_integration(sim), arrays["initial"])
        or _digest(arrays["initial"]) != source.summary["reset_integration_sha256"]
    ):
        raise ValueError(f"Reset identity differs at seed {row['seed']}")
    _restore(
        sim, SimpleNamespace(integration=arrays["initial"], goal_hold=arrays["initial_hold"].item())
    )
    history = JointHistory()
    history.reset(sim.state)
    retained = {query.state["query_index"]: query for query in line.queries}
    by_tick = defaultdict(list)
    for state in line.states:
        by_tick[state["tick"]].append(state)
    if any(tick < 0 or tick >= len(controls) for tick in by_tick):
        raise ValueError(f"Query falls outside the actuator tape at seed {row['seed']}")
    for tick, command in enumerate(controls):
        for state in by_tick.get(tick, ()):
            joint_history, motion = _query_history(sim, history, state)
            if query := retained.get(state["query_index"]):
                _export_row(sim, line, query, joint_history, motion, data, rows)
        success = sim.step(command)
        history.advance(sim.state)
        if success != (tick + 1 == len(controls)):
            raise ValueError(f"Strict completion tick differs at seed {row['seed']}: {tick + 1}")
    if (
        sim._hold != HOLD_STEPS
        or sim._hold != arrays["terminal_hold"].item()
        or not np.array_equal(_integration(sim), arrays["terminal"])
    ):
        raise ValueError(f"Strict terminal integration differs at seed {row['seed']}")


def _preflight(roots, limits):
    reports = _read_gate_reports(roots)
    gate = _gate_status(reports)
    if not gate["ready"]:
        raise ValueError(f"The paired admission gate is closed: {gate}")
    folders = {json.loads((root / "report.json").read_text())["domain"]: root for root in roots}
    trajectories = [_plan(source, limits) for source in _select_sources(reports, folders)]
    for line in trajectories:
        _read_controls(line.source)
    _budget(trajectories)
    frames = sum(query.ticks for line in trajectories for query in line.queries)
    count = sum(len(line.queries) for line in trajectories)
    raw_bytes = count * sum(
        np.dtype(dtype).itemsize * int(np.prod(shape)) for dtype, shape in ARRAYS.values()
    )
    if count > MAX_QUERIES or frames > MAX_SERVO_FRAMES or raw_bytes + 4_000_000 > MAX_BYTES:
        raise ValueError("Planned arrays or metadata are larger than the export limits")
    metadata = dict(
        schema=SCHEMA,
        split="train",
        official_score_eligible=False,
        collector_revision=SOURCE,
        camera_keys=list(CAMERA_KEYS),
        arrays={
            name: dict(dtype=np.dtype(dtype).name, shape=[count, *shape])
            for name, (dtype, shape) in ARRAYS.items()
        },
        semantic_decode_atol=SEMANTIC_ATOL,
        queries=count,
        represented_servo_frames=frames,
        physics_ticks_replayed=sum(line.source.summary["steps"] for line in trajectories),
        raw_array_bytes=raw_bytes,
        admission=gate,
        holdout_q_seeds=[
            line.source.row["seed"] for line in trajectories if line.source.partition == "q_holdout"
        ],
        actors=next(iter(reports.values()))["actors"],
        seed_exclusions=next(iter(reports.values()))["seed_exclusions"],
        source_reports={
            domain: dict(path=str(root / "report.json"), sha256=_digest_file(root / "report.json"))
            for domain, root in folders.items()
        },
        trajectories=[
            line.source.identity()
            | dict(
                queries=len(line.queries),
                represented_servo_frames=sum(q.ticks for q in line.queries),
                stage_gain_queries=sum(q.progresses for q in line.queries),
                source_tapes=line.source.tape_files,
                exclusions=dict(line.exclusions),
            )
            for line in trajectories
        ],
    )
    return trajectories, metadata


def _write(sim, trajectories, receipt, output):
    count = receipt["queries"]
    data = {
        name: np.lib.format.open_memmap(
            output / name, mode="w+", dtype=dtype, shape=(count, *shape)
        )
        for name, (dtype, shape) in ARRAYS.items()
    }
    rows = []
    for line in trajectories:
        start = len(rows)
        _replay(sim, line, data, rows)
        if len(rows) - start != len(line.queries):
            raise RuntimeError(f"Missing planned replay queries at {line.source.stem}")
    for array in data.values():
        array.flush()
    write_json(output / "queries.json", rows)
    receipt["files"] = {
        path.name: dict(bytes=path.stat().st_size, sha256=_digest_file(path))
        for path in sorted(output.iterdir())
    }
    write_json(output / "receipt.json", receipt)
    if sum(path.stat().st_size for path in output.iterdir()) > MAX_BYTES:
        raise RuntimeError("Completed export exceeded 600 MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Choose an unused output folder")
    with DiamondSim() as sim:
        trajectories, receipt = _preflight(args.reports, sim.limits)
        if args.output is None:
            print(json.dumps(receipt))
            return
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as pending:
            output = Path(pending) / "result"
            output.mkdir()
            _write(sim, trajectories, receipt, output)
            output.rename(args.output)


if __name__ == "__main__":
    main()
