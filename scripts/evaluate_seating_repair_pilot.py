"""Run the optional B1 seating repair experiment and verify exact control parity."""

import argparse
import json
import math
from copy import copy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from carried_yaw_pilot import intended_slot, load_adjustment
from evaluate_slot_reroute import AssemblyReroute
from native_held_release import write_json

from so101_diamond import macro_rollout as macro
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.learning import _load_act, seeds
from so101_diamond.motion import CartesianLine, JointMove, MotionFailure, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.scene import TURN_XY
from so101_diamond.sim import PLACEMENT_DOMAINS

JAW_OPEN = macro.STAGED_RELEASE_MIN_JAW_RAD
MAX_AGE = 120
CLEAR_HEIGHT = 0.055
REPAIR_TICKS = 320
STAGE_THREE_TICKS = 480
REPAIR_CADENCE = 6
STAGED_MIN = 0.75
UNSTAGED_MAX = 0.25


def _array_hash(digest, value):
    array = np.asarray(value)
    digest.update(f"{array.dtype.str}:{array.shape}\n".encode())
    digest.update(array.tobytes())


def _digest(value):
    if value is None:
        return None
    digest = sha256()
    if isinstance(value, dict):
        for key, array in sorted(value.items()):
            digest.update(key.encode() + b"\0")
            _array_hash(digest, array)
    else:
        _array_hash(digest, value)
    return digest.hexdigest()


def _known_slots(probabilities):
    if not np.isfinite(probabilities).all():
        return None
    staged = probabilities[:, 2]
    if np.any((staged > UNSTAGED_MAX) & (staged < STAGED_MIN)):
        return None
    return frozenset(np.flatnonzero(staged >= STAGED_MIN).tolist())


def _veto(present, blue, yaw, xy):
    # The fixed native-shadow classifier from 0b8ab06.
    if not all(math.isfinite(v) for v in (present, blue, *yaw, *xy)) or present < 0.90:
        return []
    reasons = []
    if blue <= 0.10:
        reasons.append("blue_not_up")
    if (
        blue >= 0.90
        and math.hypot(*yaw) >= 0.50
        and abs(math.degrees(math.atan2(yaw[1], yaw[0]))) >= 30
    ):
        reasons.append("large_signed_yaw_error")
    if 1000 * math.hypot(*xy) >= 12:
        reasons.append("large_xy_offset")
    return reasons


class _Gate:
    def __init__(self, factory, checkpoint, device):
        from safetensors import safe_open

        from so101_diamond.seating_observer import SeatingCrop, SeatingObserver

        self.carried, _, _, _, self.staged = factory.args
        self.device = device
        self.observer = None
        if checkpoint is None:
            return
        self.crop = SeatingCrop().to(device).eval()
        self.observer = SeatingObserver().to(device).eval()
        with safe_open(checkpoint, framework="pt", device="cpu") as file:
            if (file.metadata() or {}).get("format") != "seating_observer_v1":
                raise ValueError("Expected a static seating observer checkpoint")
            self.observer.load_state_dict({key: file.get_tensor(key) for key in file.keys()})

    def read(self, observation):
        import torch

        rgb = np.stack([observation[key] for key in CAMERA_KEYS])
        rgb = torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].to(self.device)
        joints = torch.from_numpy(observation[STATE])[None].to(self.device)
        pinch, _ = self.carried.pinch(joints)
        held, _, _ = self.carried.heads(self.carried.crop(rgb, pinch), joints)
        return (
            held.sigmoid().item(),
            float(pinch[0, 2]),
            self.staged(rgb, joints).softmax(-1)[0].cpu().numpy(),
            rgb,
            joints,
        )

    def veto(self, rgb, joints, slot):
        import torch

        target = torch.tensor([slot], dtype=torch.long, device=self.device)
        output = self.observer(self.crop(rgb, target), joints, target)
        present, blue = output.present.sigmoid().item(), output.blue_up.sigmoid().item()
        yaw, xy = output.yaw_cos_sin[0].tolist(), output.delta_xyz_m[0, :2].tolist()

        def finite(values):
            return values if np.isfinite(values).all() else None

        return _veto(present, blue, yaw, xy), {
            "present": finite(present),
            "blue_up": finite(blue),
            "yaw_cos_sin": finite(yaw),
            "delta_xy_m": finite(xy),
        }


class _RepairDeadline(macro._SpecialistRefresh):
    pass


class _PilotRollout(macro._MacroRollout):
    gate = None
    actor = None
    mode = "off"
    task = "repair"
    tick_budget = REPAIR_TICKS
    compress_after_stage_three = False
    stock_compression = "off"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.controls = sha256()
        self.tape, self.events = [], []
        self.latest_q = self.pending = self.repair = None
        self.entry = None
        self.compression_marks = []
        self.compression_pending = None
        self.partial_macros = self.repair_rejections = self.dry_queries = 0
        self.repeated_controls = 0
        if self.gate is not None:
            self.fk = copy(self.controller)
            self.fk.kinematics = mujoco.MjData(self.sim.model)

    def _expire(self, reason):
        if self.pending is not None:
            self.pending["event"]["status"] = reason
            self.pending = None

    def _track_open(self, command):
        if self.gate is None or self.entry is not None:
            return
        old = self.last_command[-1]
        jaw = np.clip(command[-1], *self.sim.limits[-1])
        if jaw < JAW_OPEN <= old:
            self._expire("next_issued_close")
        if old < JAW_OPEN <= jaw and self.adjust_primary and self.latest_q is not None:
            self._expire("subsequent_open")
            endpoint = self.fk.forward_pose(np.clip(command, *self.sim.limits.T))[0]
            slot = intended_slot(endpoint)
            if slot is None or np.linalg.norm(endpoint[:2] - TURN_XY) <= 0.020:
                return
            event = {
                "slot": slot,
                "open_tick": self.steps + 1,
                "issued_pinch_m": endpoint.tolist(),
                "status": "waiting_clear",
            }
            self.events.append(event)
            self.pending = {"event": event, "prior": self.latest_q}

    def _send(self, command):
        if self.repair is not None and self.steps >= self.repair["deadline"]:
            raise _RepairDeadline
        self._track_open(command)
        before = self.steps
        previous = self.last_command
        try:
            super()._send(command)
        finally:
            if self.steps != before:
                _array_hash(self.controls, self.last_command)
                if self.repair is not None:
                    repeated = np.array_equal(previous, self.last_command)
                    self.repeated_controls = self.repeated_controls + 1 if repeated else 0
                    if self.task == "stage-three" and self.sim.state[-1] <= 0.25:
                        self.repair["closed_since_entry"] = True

    def _consider(self, observation):
        if self.pending is None or self.entry is not None:
            return
        event, (prior_tick, prior) = self.pending["event"], self.pending["prior"]
        slot = event["slot"]
        if max(self.steps - event["open_tick"], event["open_tick"] - 1 - prior_tick) > MAX_AGE:
            self._expire("stale")
            return
        if not float(observation[STATE][-1]) >= JAW_OPEN:
            return
        held, pinch_z, after, rgb, joints = self.gate.read(observation)
        if not (0 <= held <= 0.20 and pinch_z >= CLEAR_HEIGHT):
            return
        self.pending = None
        pre_held, _, before, _, _ = self.gate.read(prior)
        prior_slots, current_slots = _known_slots(before), _known_slots(after)
        stock_probe = self.stock_compression != "off"
        event.update(
            prior_query_tick=prior_tick,
            query_tick=self.steps,
            pre_held=pre_held if math.isfinite(pre_held) else None,
            post_held=held,
            pinch_z_m=pinch_z,
            slots_before=before.tolist() if np.isfinite(before).all() else None,
            slots_after=after.tolist() if np.isfinite(after).all() else None,
        )
        if (
            not (0.90 <= pre_held <= 1 and float(prior[STATE][-1]) <= 0.25)
            or prior_slots is None
            or len(prior_slots) > (3 if stock_probe else 2)
            or slot in prior_slots
            or before[slot, 0] < STAGED_MIN
        ):
            event["status"] = "prior_unknown_or_not_free"
        elif current_slots is None or current_slots - {slot} != prior_slots:
            event["status"] = "prior_staging_changed_or_unknown"
        elif slot not in current_slots:
            event["status"] = "old_not_staged"
        elif stock_probe:
            if len(prior_slots) != 3:
                event["status"] = "not_fourth_release"
                return
            reasons, signals = self.gate.veto(rgb, joints, slot)
            self._nominate_compression(observation, "stock", slot, event, reasons, signals)
        elif self.task == "stage-three":
            if len(prior_slots) != 2:
                event["status"] = "not_third_release"
                return
            last = next(i for i in range(len(after)) if i not in current_slots)
            if after[last, 0] < STAGED_MIN:
                event["status"] = "remaining_slot_not_confidently_empty"
                return
            if self.gate.observer is not None:
                reasons, signals = self.gate.veto(rgb, joints, slot)
                event.update(veto_reasons=reasons, seating=signals)
                if reasons:
                    event["status"] = "third_seat_vetoed"
                    return
            self._activate(event, last)
        else:
            reasons, signals = self.gate.veto(rgb, joints, slot)
            event.update(veto_reasons=reasons, seating=signals)
            if not reasons:
                event["status"] = "veto_abstained"
            else:
                self._activate(event, slot)

    def _activate(self, event, slot):
        event["goal_slot"] = slot
        if self.mode == "abstain":
            event["status"] = "forced_abstention"
            return
        event["status"] = "activated"
        self.repair = {
            "slot": slot,
            "deadline": self.steps + self.tick_budget,
            "closed_since_entry": False,
        }
        self.entry = event | {"actuators_before": self.controls.hexdigest()}
        self.actor[0].reset()

    def _stage_three_finished(self, observation):
        if not (
            self.task == "stage-three"
            and self.repair["closed_since_entry"]
            and observation[STATE][-1] >= JAW_OPEN
        ):
            return False
        held, height, scores, rgb, joints = self.gate.read(observation)
        staged = _known_slots(scores)
        if not (
            0 <= held <= 0.20 and height >= CLEAR_HEIGHT and staged is not None and len(staged) == 4
        ):
            return False
        if self.gate.observer is None:
            return True
        slot = self.repair["slot"]
        reasons, signals = self.gate.veto(rgb, joints, slot)
        if self.compress_after_stage_three:
            self._nominate_compression(
                observation,
                "stage_three",
                slot,
                {"post_held": held, "pinch_z_m": height, "slots_after": scores.tolist()},
                reasons,
                signals,
            )
        return not reasons

    def _nominate_compression(self, observation, origin, slot, evidence, reasons, signals):
        event = evidence | {
            "origin": origin,
            "slot": slot,
            "query_tick": self.steps,
            "jaw_rad": float(observation[STATE][-1]),
            "actuators_before": self.controls.hexdigest(),
            "seating": signals,
            "veto_reasons": reasons,
        }
        self.compression_marks.append(event)
        if reasons:
            event["status"] = "last_seat_vetoed"
        elif (
            signals["present"] is None
            or signals["present"] < 0.90
            or any(value is None for value in signals.values())
        ):
            event["status"] = "last_seat_uncertain"
        elif not self._read_pinch(self.fk.kinematics)[2] >= macro.STAGED_RELEASE_MIN_PINCH_Z_M:
            event["status"] = "incumbent_clearance_unconfirmed"
        else:
            event["status"] = "candidate"
            self.compression_pending = event
        if origin == "stock":
            evidence["status"] = event["status"]

    def _finish_repair(self, reason):
        if self.repair is not None:
            self.entry.update(
                end_tick=self.steps,
                repair_ticks=self.steps - self.entry["query_tick"],
                termination=reason,
            )
            self.repair = None

    def _repair_commands(self, observation):
        from so101_diamond.motion_context import DESIRED_STAGING_SLOT

        self.adjust_primary = False
        goal = np.asarray(self.repair["slot"], dtype=np.int64)
        observations = [observation | {DESIRED_STAGING_SLOT: goal}]
        return macro._predict_specialist(self, observations, self.actor, REPAIR_CADENCE)

    def _execute(self, prediction):
        if self.repair is None:
            return super()._execute(prediction)
        start = self.steps
        self.repeated_controls = 0
        try:
            super()._execute(prediction)
        except (_RepairDeadline, MotionFailure):
            elapsed = self.steps - start
            if elapsed:
                motion = macro.decode_motion(
                    prediction[:MOTION_OUTPUT_SIZE],
                    self.sim.limits,
                    self.limit - start,
                    spatial=self.spatial,
                )
                position, frame, jaw = self.controller.forward_pose(self.last_command)
                settle = self.repeated_controls
                moves = elapsed - settle
                if isinstance(motion, JointMove):
                    partial = JointMove(self.last_command.copy(), moves, settle)
                elif isinstance(motion, CartesianLine):
                    partial = CartesianLine(position, frame, motion.speed, settle)
                else:
                    partial = PoseMove(position, frame, jaw, moves, settle)
                self.motion_history.append(partial)
                self.partial_macros += 1
            raise

    def _record_recovery_motion(self, *, rejected):
        if self.repair is None:
            return super()._record_recovery_motion(rejected=rejected)
        self.repair_rejections += int(rejected)

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            self._expire("episode_end")
            self._finish_repair("episode_end")
            result["repair_pilot"] = {
                "actuator_sha256": self.controls.hexdigest(),
                "queries": self.tape,
                "opens": self.events,
                "entry": self.entry,
                "partial_macros": self.partial_macros,
                "repair_rejections": self.repair_rejections,
                "compression": self.compression_marks,
            }
        return result


def _run_b1(args, factory, gate, repair):
    base_handoff, base_primary = macro._predict_assembly_handoff, macro._primary_chunk
    base_predict = macro._predict_macro_outputs
    trace, observation, policies = None, None, {}
    validated = False

    class Watch(_PilotRollout):
        pass

    Watch.gate, Watch.actor, Watch.mode = gate, repair, args.mode
    Watch.task = args.task
    Watch.tick_budget = args.stage_three_ticks if args.task == "stage-three" else REPAIR_TICKS
    Watch.compress_after_stage_three = args.compress_after_stage_three
    Watch.stock_compression = args.stock_compression

    def predict(policy, preprocess, observations, count, **kwargs):
        output = base_predict(policy, preprocess, observations, count, **kwargs)
        trace["calls"].append(
            {
                "actor": policies[id(policy)],
                "input": _digest(observations[0]),
                "outputs": [_digest(value) for value in output],
            }
        )
        return output

    def primary(rollout, actor, commands, estimate, count, *, compressing=False):
        output = base_primary(rollout, actor, commands, estimate, count, compressing=compressing)
        trace["selected"] = "q"
        if rollout.gate is not None and not compressing:
            rollout._consider(observation)
            rollout.latest_q = (rollout.steps, observation)
            if rollout.repair is not None:
                trace["selected"] = "repair"
                return rollout._repair_commands(observation)
        return output

    def handoff(rollout, observations, actor, *positional, **actors):
        nonlocal trace, observation, policies, validated
        if repair is not None and not validated:
            macro._validate_staged_policy(actor[0], repair[0], label="seating repair")
            if rollout.recover_joint_target:
                raise ValueError("Repair requires the verified incumbent joint-fallback setting")
            validated = True
        observation = observations[0]
        policies = {id(actor[0]): "q"}
        for name in ("staged", "late_assembly", "assembly_recovery"):
            if actors.get(name) is not None:
                policies[id(actors[name][0])] = name
        if repair is not None:
            policies[id(repair[0])] = "repair"
        trace = {
            "tick": rollout.steps,
            "actuators_before": rollout.controls.hexdigest(),
            "observation": _digest(observation),
            "calls": [],
        }
        if rollout.repair is not None:
            if rollout.steps >= rollout.repair["deadline"]:
                if rollout.compress_after_stage_three:
                    rollout._stage_three_finished(observation)
                rollout._finish_repair("horizon")
            elif rollout._stage_three_finished(observation):
                rollout._finish_repair("clear_four_slot_observation")
            else:
                same_tick = bool(rollout.tape and rollout.steps == rollout.tape[-1]["tick"])
                rollout.dry_queries = rollout.dry_queries + 1 if same_tick else 0
                if rollout.dry_queries >= 32:
                    rollout._finish_repair("zero_tick_query_stall")
        if rollout.repair is not None:
            trace["selected"] = "repair"
            output = rollout._repair_commands(observation)
        else:
            output = base_handoff(rollout, observations, actor, *positional, **actors)
        trace.setdefault("selected", trace["calls"][-1]["actor"])
        if rollout.compression_pending is not None:
            event = rollout.compression_pending
            rollout.compression_pending = None
            if trace["selected"] != "q":
                event["status"] = "native_specialist_selected"
                event["native_actor"] = trace["selected"]
            elif args.stock_compression == "shadow":
                event["status"] = "shadow"
            else:
                event["status"] = "activated"
                trace["selected"] = "observed_compression"
                rollout.staged_cadence_step = rollout.steps
                rollout.adjust_primary = False
                output = macro._predict_specialist(
                    rollout, observations, actors["staged"], actors["staged_motions_per_query"]
                )
        if trace["selected"] not in ("q", "repair"):
            rollout._expire("native_specialist_selected")
            rollout.latest_q = None
        trace["chunk"] = _digest(output)
        rollout.tape.append(trace)
        return output

    bundle = args.bundle.resolve()
    with (
        patch.object(macro, "_MacroRollout", Watch),
        patch.object(macro, "_predict_macro_outputs", predict),
        patch.object(macro, "_primary_chunk", primary),
        patch.object(macro, "_predict_assembly_handoff", handoff),
    ):
        return macro.evaluate_macro(
            str(bundle / "q"),
            args.device,
            "mixed",
            seeds(args.split, args.seed_offset, args.episodes),
            3600,
            domain=args.domain,
            batch_size=1,
            motions_per_query=6,
            staged_checkpoint=str(bundle / "compression"),
            staged_motions_per_query=3,
            staged_yaw_tolerance_deg=30,
            staged_release_gate="required",
            recover_gripper=True,
            recover_upward_line=True,
            assembly_recovery_checkpoint=str(bundle / "recovery"),
            assembly_recovery_motions_per_query=3,
            assembly_recovery_before_first_stage=True,
            late_assembly_checkpoint=str(bundle / "final-correction"),
            late_assembly_motions_per_query=3,
            primary_adjustment_factory=lambda: AssemblyReroute(
                factory, refresh_after_redirect=True
            ),
        )


def _evaluate(args):
    factory, inputs = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    gate = repair = None
    if args.mode != "off" or args.stock_compression != "off":
        gate = _Gate(factory, args.seating_checkpoint, args.device)
    actor_checkpoint = (
        args.next_slot_checkpoint if args.task == "stage-three" else args.repair_checkpoint
    )
    if args.mode != "off" and actor_checkpoint is not None:
        repair = _load_act(str(actor_checkpoint), args.device)[:2]
        if (
            not repair[0].config.use_desired_staging_slot
            or repair[0].config.chunk_size < REPAIR_CADENCE
        ):
            raise ValueError("Expected desired-slot repair ACT with the validated cadence")
    report = _run_b1(args, factory, gate, repair)
    report.update(
        split=args.split,
        seed_offset=args.seed_offset,
        mode=args.mode,
        task=args.task,
        compress_after_stage_three=args.compress_after_stage_three,
        stock_compression=args.stock_compression,
        incumbent="a4d990f",
        carried_observer=str(args.carried_yaw_checkpoint.resolve()),
        reroute=inputs,
        repair_tick_limit=args.stage_three_ticks if args.task == "stage-three" else REPAIR_TICKS,
        veto_revision="0b8ab06" if gate is not None and gate.observer is not None else None,
        seating_checkpoint=(
            str(args.seating_checkpoint.resolve())
            if gate is not None and gate.observer is not None
            else None
        ),
        repair_checkpoint=str(actor_checkpoint.resolve()) if repair is not None else None,
    )
    write_json(args.report, report)


def _verify_prefix(stock, tested, marker, dispatch, actor, seed):
    index = next(
        (i for i, query in enumerate(tested["queries"]) if query["selected"] == dispatch),
        len(stock["queries"]),
    )
    if index >= len(stock["queries"]):
        raise ValueError(f"Intervention has no matched native query at seed {seed}")
    baseline, first = stock["queries"][index], tested["queries"][index]
    if (
        stock["queries"][:index] != tested["queries"][:index]
        or baseline["selected"] != "q"
        or baseline["tick"] != first["tick"]
        or first["tick"] != marker["query_tick"]
        or baseline["observation"] != first["observation"]
        or baseline["actuators_before"] != first["actuators_before"]
        or baseline["actuators_before"] != marker["actuators_before"]
        or not first["calls"]
        or first["calls"][-1]["actor"] != actor
        or (actor == "staged" and first["calls"][-1]["input"] != first["observation"])
        or baseline["calls"] != first["calls"][:-1]
    ):
        raise ValueError(f"Intervention changed the native prefix at seed {seed}")


def _verify(reference, candidate):
    before, after = (json.loads(path.read_text()) for path in (reference, candidate))
    config = (
        "incumbent",
        "split",
        "seed_offset",
        "domain",
        "carried_observer",
        "reroute",
        "checkpoint",
        "staged_checkpoint",
        "late_assembly_checkpoint",
        "assembly_recovery_checkpoint",
        "max_steps",
    )
    compression_pair = (
        before["mode"] == after["mode"] == "active"
        and before.get("task") == after.get("task") == "stage-three"
        and not before.get("compress_after_stage_three", False)
        and after.get("compress_after_stage_three")
        and all(
            before[key] == after[key]
            for key in ("repair_tick_limit", "seating_checkpoint", "repair_checkpoint")
        )
    )
    native_reference = before["mode"] == "off" and before.get("stock_compression", "off") == "off"
    if not (compression_pair or native_reference) or any(
        before[key] != after[key] for key in config
    ):
        raise ValueError(
            "Expected matched B1 settings and a stock-off or matched stage-three reference"
        )
    stage_three = after.get("task") == "stage-three"
    limit = after.get("repair_tick_limit", REPAIR_TICKS)
    if not 1 <= limit <= 3600 or (not stage_three and limit != REPAIR_TICKS):
        raise ValueError("Unexpected pilot servo cap")
    gained = lost = activated = baseline_successes = successes = 0
    compressed = shadow = 0
    coverage = {
        name: {"episodes": 0, "candidate_seeds": 0}
        for name in ("full_success", "failed_peak_three", "failed_other")
    }
    for original, branch in zip(before["episodes"], after["episodes"], strict=True):
        if any(original[key] != branch[key] for key in ("seed", "domain", "group", "arm_profile")):
            raise ValueError("Reset identities differ")
        stock, tested = (episode["repair_pilot"] for episode in (original, branch))
        entry = tested["entry"]
        marks = tested.get("compression", ())
        latches = [mark for mark in marks if mark["status"] == "activated"]
        if len(latches) > 1:
            raise ValueError("Expected at most one observed compression latch")
        latch = next(iter(latches), None)
        if latch is not None and not (
            (latch["origin"] == "stock" and after.get("stock_compression") == "active")
            or (
                latch["origin"] == "stage_three"
                and after.get("compress_after_stage_three") is True
                and entry is not None
            )
        ):
            raise ValueError("Observed compression latch is inconsistent with its experiment mode")
        compressed += latch is not None
        shadow += any(mark["status"] == "shadow" for mark in marks)
        if stage_three:
            group = (
                "full_success"
                if original["success"]
                else "failed_peak_three"
                if original["peak_cubes_in_staging_tolerance"] == 3
                else "failed_other"
            )
            coverage[group]["episodes"] += 1
            coverage[group]["candidate_seeds"] += entry is not None or any(
                event["status"] == "forced_abstention" for event in tested["opens"]
            )
        if entry is not None:
            if after["mode"] != "active" or not 0 <= entry["repair_ticks"] <= limit:
                raise ValueError(f"Illegal repair at seed {original['seed']}")
            activated += 1
        if not compression_pair and entry is not None:
            _verify_prefix(stock, tested, entry, "repair", "repair", original["seed"])
        elif latch is not None:
            _verify_prefix(stock, tested, latch, "observed_compression", "staged", original["seed"])
        else:
            if (
                stock["actuator_sha256"] != tested["actuator_sha256"]
                or stock["queries"] != tested["queries"]
                or any(
                    value != branch[key] for key, value in original.items() if key != "repair_pilot"
                )
            ):
                raise ValueError(f"Unactivated episode diverged at seed {original['seed']}")
        gained += int(branch["success"] and not original["success"])
        lost += int(original["success"] and not branch["success"])
        baseline_successes += original["success"]
        successes += branch["success"]
    print(
        json.dumps(
            {
                "paired": len(before["episodes"]),
                "activated": activated,
                "compression_latches": compressed,
                "compression_shadow_seeds": shadow,
                "baseline_successes": baseline_successes,
                "successes": successes,
                "gains": gained,
                "losses": lost,
                **({"stage_three_coverage": coverage} if stage_three else {}),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    evaluate = modes.add_parser("evaluate")
    evaluate.add_argument("bundle", type=Path)
    evaluate.add_argument("--mode", choices=("off", "abstain", "active"), default="off")
    evaluate.add_argument("--task", choices=("repair", "stage-three"), default="repair")
    evaluate.add_argument("--stage-three-ticks", type=int, default=STAGE_THREE_TICKS)
    evaluate.add_argument("--compress-after-stage-three", action="store_true")
    evaluate.add_argument("--stock-compression", choices=("off", "shadow", "active"), default="off")
    evaluate.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument("--seed-offset", type=int, required=True)
    evaluate.add_argument("--episodes", type=int, default=4)
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--report", type=Path, required=True)
    for name in ("carried-yaw", "slot-feasibility", "staged-slots"):
        evaluate.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    for name in ("seating", "repair", "next-slot"):
        evaluate.add_argument(f"--{name}-checkpoint", type=Path)
    verify = modes.add_parser("verify")
    verify.add_argument("off", type=Path)
    verify.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        _verify(args.off, args.candidate)
    else:
        if args.report.exists():
            parser.error("Choose an unused pilot report")
        if args.compress_after_stage_three and (
            args.task != "stage-three" or args.mode != "active" or args.seating_checkpoint is None
        ):
            parser.error(
                "Stage-three compression requires an active stage-three ACT and seating observer"
            )
        if args.stock_compression != "off" and (
            args.mode != "off" or args.seating_checkpoint is None
        ):
            parser.error("Stock compression requires --mode off and the fixed seating observer")
        if args.task == "stage-three":
            if not 1 <= args.stage_three_ticks <= 3600:
                parser.error("Stage-three budget must be between 1 and 3600 ticks")
            if args.mode == "active" and args.next_slot_checkpoint is None:
                parser.error("Active stage three requires --next-slot-checkpoint")
        elif args.mode != "off" and (
            args.repair_checkpoint is None or args.seating_checkpoint is None
        ):
            parser.error("The pilot requires seating and repair checkpoints")
        _evaluate(args)


if __name__ == "__main__":
    main()
