"""Diagnostic-only capture of exact pre-query state during a physical hold."""

from hashlib import sha256

import numpy as np
from native_held_release import _held_geometry

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.joint_history import JOINT_HISTORY
from so101_diamond.macro_rollout import LIFT_HOLD_STEPS
from so101_diamond.motion_context import MOTION_HISTORY
from so101_diamond.recovery import _snapshot

BLUE_UP_MIN = 0.96
HELD_SEARCH_LIMIT = 800
HELD_PLACEMENT_LIMIT = 200
CONTROL_RECEIPT_ENCODING = "row_major_little_endian_float64_actuator_targets"


class ControlDigest:
    def __init__(self):
        self.digest = sha256()
        self.ticks = 0

    def observe(self, rollout):
        self.digest.update(np.asarray(rollout.last_command, dtype="<f8").tobytes())
        self.ticks += 1

    def receipt(self, result):
        if self.ticks != result["ticks"]:
            raise RuntimeError("Control receipt does not cover every executed servo tick")
        return {"servo_targets_sha256": self.digest.hexdigest(), "servo_target_ticks": self.ticks}


class HeldCapture:
    def __init__(self, candidates, occupied, *, native_partial=False):
        self.candidates = candidates
        self.occupied = occupied
        self.native_partial = native_partial
        self.streak = 0
        self.streak_cube = None
        self.first_qualified_tick = None
        self.frame = None
        self.receipt = None
        self.held_cube = None
        self.controls = ControlDigest()

    def observe(self, rollout):
        self.controls.observe(rollout)
        sim = rollout.sim
        eligible = [
            cube
            for cube in self.candidates
            if rollout.disturb_tick is None
            and rollout.lift_score.held[cube] > 0
            and sim.data.xmat[sim.cubes[cube], 8] >= BLUE_UP_MIN
        ]
        cube = eligible[0] if len(eligible) == 1 else None
        if cube is None:
            self.streak = 0
        else:
            self.streak = self.streak + 1 if cube == self.streak_cube else 1
        self.streak_cube = cube
        if self.streak >= LIFT_HOLD_STEPS and self.first_qualified_tick is None:
            self.first_qualified_tick = rollout.steps

    def before_query(self, rollout, observation):
        if rollout.disturb_tick is not None:
            return "held_search_prior_disturbed"
        if rollout.first_strict_hold_tick is not None:
            return "held_search_already_placed"
        if self.streak < LIFT_HOLD_STEPS:
            return None
        sim, cube = rollout.sim, self.streak_cube
        if np.flatnonzero(rollout.lift_score.pad_support(sim) == 3).tolist() != [cube]:
            return None
        if (
            not self.native_partial
            and _held_geometry(sim, rollout.scores[0].probe, cube) != self.occupied
        ):
            return None
        if self.frame is not None:
            raise RuntimeError("Held continuation can capture only the first eligible query")
        motions = rollout.motion_history.observe()
        if (
            not np.array_equal(rollout.last_command, sim.data.ctrl[sim.actions])
            or not np.array_equal(observation[STATE], sim.state)
            or not np.array_equal(observation[STATE], rollout.history.samples()[-1])
            or not np.array_equal(observation[JOINT_HISTORY], rollout.history.observation())
            or not np.array_equal(observation[MOTION_HISTORY], motions)
        ):
            raise ValueError(
                "Held query inputs differ from the live measured and executed histories"
            )
        start = _snapshot(
            sim,
            rollout.history,
            rollout.steps,
            "native_validation_held_continuation"
            if self.native_partial
            else "prepared_validation_held_continuation",
            len(self.occupied),
            occupied_slots=tuple(sorted(self.occupied)),
            motion_prehistory=motions,
        )
        rgb = np.stack([observation[key] for key in CAMERA_KEYS])
        self.frame = (start, rgb)
        self.held_cube = cube
        self.receipt = {
            "capture_tick": rollout.steps,
            "query_index": rollout.queries + 1,
            "integration_sha256": sha256(start.integration.tobytes()).hexdigest(),
            "rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
            "q_rad": start.joint_history[-1].tolist(),
            "joint_history_sha256": sha256(start.joint_history.tobytes()).hexdigest(),
            "motion_prehistory_sha256": sha256(motions.tobytes()).hexdigest(),
            "last_actuator_target": rollout.last_command.tolist(),
        }
        return "held_captured_before_query"

    def _admission(self, prefix):
        if self.frame is not None:
            return "admitted"
        if prefix["prior_staging_disturbed_tick"] is not None:
            return "prior_staging_disturbed"
        if prefix["first_strict_intended_slot_hold_tick"] is not None:
            return "already_placed_before_capture"
        if self.first_qualified_tick is not None:
            return "qualified_hold_not_live_at_query"
        if self.native_partial:
            if prefix["loose_cube_lift_tick"] is None:
                return "no_loose_cube_lifted"
        elif prefix["remaining_cube_lift_tick"] is None:
            return "remaining_cube_not_lifted"
        return "no_qualified_blue_up_hold"

    def report(self, prefix):
        return {
            "held_admission": self._admission(prefix),
            "q_prefix": prefix
            | self.controls.receipt(prefix)
            | {"first_qualified_held_tick": self.first_qualified_tick},
        }
