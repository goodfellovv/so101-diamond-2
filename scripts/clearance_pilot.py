"""Shadow or execute a learned clearance motion at a native macro boundary."""

import json
from collections import Counter
from hashlib import file_digest

import numpy as np
import torch
from safetensors import safe_open

from evaluate_seating_repair_pilot import _digest, _PilotRollout
from so101_diamond import macro_rollout as macro
from so101_diamond.clearance import (
    FORMAT,
    RISK_THRESHOLD,
    ClearanceHead,
    decode_action,
    load_observer,
    observable_features,
)
from so101_diamond.motion import CartesianLine, MotionFailure, PoseMove, line_steps
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.scene import CAMERAS
from so101_diamond.sim import FPS

OPEN_JAW = 0.28
LOW_HEIGHT_M = 0.055
RELEASE_SETTLE_TICKS = 15
RECENT_TICKS = 99
STABLE_SLOT_CONFIDENCE = 0.75
ROLES = {"q": 0, "late_assembly": 1}


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_rollout(args):
    observer = load_observer(args.staged_slots_checkpoint, args.device)
    head = ClearanceHead()
    with safe_open(args.clearance_checkpoint, framework="pt", device="cpu") as file:
        metadata = file.metadata()
        if (
            not metadata or metadata.get("format") != FORMAT
            or metadata.get("staged_slots_sha256") != _sha(args.staged_slots_checkpoint)
        ):
            raise ValueError("Clearance weights require the frozen RGB observer used for fitting")
        head.load_state_dict({name: file.get_tensor(name) for name in file.keys()})
    head = head.to(args.device).eval()

    class ClearanceRollout(_PilotRollout):
        def __init__(self, *positional, **keywords):
            super().__init__(*positional, **keywords)
            self.last_open_tick = None
            self.clearance_event = None
            self.clearance_counts = Counter()

        def _send(self, command):
            issued = command[-1]
            if issued < OPEN_JAW:
                self.last_open_tick = None
            elif self.last_command[-1] < OPEN_JAW and self._read_pinch()[2] < LOW_HEIGHT_M:
                self.last_open_tick = self.steps + 1
            return super()._send(command)

        @torch.inference_mode()
        def _score_clearance(self, prediction, q, role):
            raw = self.primary_observe()
            rgb = np.stack([raw[f"observation.images.{camera}"] for camera in CAMERAS])
            proposal = np.zeros(25, dtype=np.float32)
            proposal[:len(prediction)] = prediction
            states = (rgb, q, self.history.observation(), self.motion_history.observe(),
                      proposal, np.asarray(role, dtype=np.float32))
            image, *inputs = [torch.as_tensor(value, device=args.device)[None] for value in states]
            image = image.permute(0, 1, 4, 2, 3)
            probabilities = observer(image, inputs[0]).softmax(-1)
            if (probabilities[0, :, 2] >= STABLE_SLOT_CONFIDENCE).sum().item() < 2:
                return None
            values = observable_features(observer, image, *inputs, probabilities=probabilities)
            logit, motion = head(values)
            return float(logit.sigmoid().item()), decode_action(motion)[0].cpu().numpy(), _digest(rgb)

        def _execute(self, prediction):
            selected = self.tape[-1]["selected"]
            if (
                self.clearance_event is not None or self.last_open_tick is None
                or not RELEASE_SETTLE_TICKS <= self.steps - self.last_open_tick <= RECENT_TICKS
                or selected not in ROLES
                or self.history is None or self.motion_history is None
            ):
                return super()._execute(prediction)
            q = self.sim.state.astype(np.float32)
            position, frame, _ = self.controller.forward_pose(q)
            if (
                min(q[-1], self.last_command[-1]) < OPEN_JAW or position[2] >= LOW_HEIGHT_M
                or len(prediction) not in (20, 25) or not np.isfinite(prediction).all()
            ):
                return super()._execute(prediction)
            try:
                proposed = macro.decode_motion(
                    prediction[:MOTION_OUTPUT_SIZE], self.sim.limits, self.limit - self.steps, spatial=True
                )
            except ValueError:
                return super()._execute(prediction)
            if not isinstance(proposed, (CartesianLine, PoseMove)) or (
                isinstance(proposed, PoseMove) and proposed.gripper < OPEN_JAW
            ):
                return super()._execute(prediction)
            self.clearance_counts["eligible"] += 1
            scored = self._score_clearance(prediction, q, ROLES[selected])
            if scored is None:
                self.clearance_counts["fewer_than_two_rgb_staged_slots"] += 1
                return super()._execute(prediction)
            risk, parameters, rgb_sha = scored
            if risk < RISK_THRESHOLD:
                return super()._execute(prediction)
            height, speed, settle = parameters.tolist()
            target = np.r_[position[:2], height]
            if (
                not np.isfinite([risk, height, speed, settle]).all()
                or not 0.071 <= height <= 0.085 or not 0.10 <= speed <= 0.20
                or not 0 <= settle <= 5
                or line_steps(position, target, FPS, speed) + round(settle) > 18
            ):
                self.clearance_counts["motion_outside_calibration"] += 1
                return super()._execute(prediction)
            self.clearance_event = dict(
                status="shadow" if args.clearance_mode == "shadow" else "issued",
                query_index=len(self.tape) - 1,
                query=self.tape[-1],
                actuators_before=self.controls.hexdigest(),
                measured_rgb_sha256=rgb_sha,
                measured_q_sha256=_digest(q),
                proposal_sha256=_digest(prediction),
                role=selected,
                tick=self.steps,
                macro=self.macros,
                open_age_ticks=self.steps - self.last_open_tick,
                risk=risk,
                target_m=target.tolist(),
                speed_m_s=speed,
                settle_ticks=round(settle),
            )
            if args.clearance_mode == "shadow":
                return super()._execute(prediction)
            motion = CartesianLine(target, frame, speed, round(settle))
            self.controller.target = self.last_command.astype(float)
            start = self.steps
            try:
                self.controller.execute(motion)
            except MotionFailure:
                self.clearance_event.update(status="rejected", ticks=self.steps - start)
                raise
            except (macro._SpecialistRefresh, macro._SpecialistTimeout, macro._EpisodeDone):
                self.clearance_event.update(status="interrupted", ticks=self.steps - start)
                raise
            self.motion_history.append(motion)
            self.clearance_event.update(status="awaiting_observation", ticks=self.steps - start)
            raise macro._SpecialistRefresh

        def run_predictions(self, predictions):
            marker = self.clearance_event
            if marker is not None and marker["status"] == "awaiting_observation":
                query = self.tape[-1]
                if (
                    query["tick"] != marker["tick"] + marker["ticks"]
                    or query["actuators_before"] != self.controls.hexdigest()
                    or query["observation"] == marker["query"]["observation"]
                ):
                    raise RuntimeError("Clearance handoff is missing its fresh RGB query")
                marker.update(status="fresh_observation", resume=query)
            result = super().run_predictions(predictions)
            if result is not None:
                result["clearance"] = dict(counts=dict(self.clearance_counts), event=self.clearance_event)
            return result

    return ClearanceRollout, dict(
        mode=args.clearance_mode, checkpoint_sha256=_sha(args.clearance_checkpoint),
        staged_slots_sha256=metadata["staged_slots_sha256"], risk_threshold=RISK_THRESHOLD,
        minimum_release_ticks=RELEASE_SETTLE_TICKS,
        minimum_staged_slot_probability=STABLE_SLOT_CONFIDENCE,
    )


def verify(reference_path, changed_path):
    reference = json.loads(reference_path.read_bytes())
    changed = json.loads(changed_path.read_bytes())
    mode = changed["clearance"]["mode"]
    if mode not in ("shadow", "active"):
        raise ValueError("Expected shadow or active clearance report")
    expected = "off" if mode == "shadow" else "shadow"
    previous = reference.get("clearance", {})
    if previous.get("mode", "off") != expected or any(
        reference[key] != changed[key] for key in ("domain", "split", "seed_offset", "max_steps")
    ):
        raise ValueError("Expected prior clearance arm on the same fixed seed window")
    if previous and previous["checkpoint_sha256"] != changed["clearance"]["checkpoint_sha256"]:
        raise ValueError("The same fitted clearance checkpoint must be used in both arms")
    counts = Counter()
    for q, tested in zip(reference["episodes"], changed["episodes"], strict=True):
        if any(q[key] != tested[key] for key in ("seed", "domain", "group", "arm_profile")):
            raise ValueError("Clearance arms start from different physical families")
        baseline = {key: value for key, value in q.items() if key != "clearance"}
        observed = {key: value for key, value in tested.items() if key != "clearance"}
        marker = tested["clearance"]["event"]
        if mode == "shadow" or marker is None:
            if baseline != observed:
                raise ValueError(f"Unchanged native trajectory diverged at seed {q['seed']}")
            counts["exact_unchanged"] += 1
        if mode == "active":
            shadow = q["clearance"]["event"]
            if (marker is None) != (shadow is None):
                raise ValueError(f"Clearance proposal differs at seed {q['seed']}")
            if marker is not None:
                prefix = shadow["query_index"] + 1
                keys = set(shadow) - {"status"}
                if (
                    any(shadow[key] != marker[key] for key in keys)
                    or q["repair_pilot"]["queries"][:prefix] != tested["repair_pilot"]["queries"][:prefix]
                ):
                    raise ValueError(f"Native macro prefix differs at seed {q['seed']}")
        counts.update(
            episodes=1, q=int(q["success"]), candidate=int(tested["success"]),
            gains=int(tested["success"] and not q["success"]),
            losses=int(q["success"] and not tested["success"]),
            proposals=int(marker is not None),
        )
        if marker is not None:
            counts[marker["status"]] += 1
    print(json.dumps(dict(mode=mode, **counts)))
