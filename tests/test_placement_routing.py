from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from weakref import ref

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from so101_diamond.cube_labels import encode_cube_poses
from so101_diamond.macro_rollout import (
    STAGING_CENTERS,
    _LiftScore,
    _load_lift_hold_classifier,
    _load_lift_observer,
    _load_turn_classifier,
    _MacroRollout,
    _PlacementTimeout,
    _predict_assembly_handoff,
    _predict_placement_handoff,
    _SpecialistRefresh,
    evaluate_macro,
)
from so101_diamond.motion import MotionFailure
from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import (
    ASSEMBLY_RECOVERY_REJECTIONS,
    ASSEMBLY_RECOVERY_STALL_TICKS,
    ASSEMBLY_RECOVERY_TICK_LIMIT,
    LATE_ASSEMBLY_TICK_LIMIT,
    LIFT_RECOVERY_TICK_LIMIT,
    MIDPOINT_RECOVERY_TICK_LIMIT,
    PLACEMENT_RETRY_DELAY,
    PLACEMENT_TICK_LIMIT,
    SPECIALIST_RETRY_DELAY,
    TURN_TICK_LIMIT,
    AssemblyRecoveryRouting,
    LateAssemblyRouting,
    LiftRecoveryRouting,
    MidpointRecoveryRouting,
    PlacementRouting,
    TurnRouting,
    estimated_staged_count,
)
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW, HALF_CUBE, TURN_XY
from so101_diamond.waypoint_labels import TaskPhase

PINCH = np.array([0.23, 0.0, 0.075])


def _poses(*, held: bool, blue_up: bool = True, at_turn: bool = False) -> np.ndarray:
    positions = np.column_stack((STAGING_CENTERS, np.full(CUBE_COUNT, HALF_CUBE)))
    frames = np.tile(np.eye(3), (CUBE_COUNT, 1, 1))
    if held:
        positions[0] = PINCH + [0.005, 0, 0]
    elif at_turn:
        positions[0, :2] = TURN_XY
    if not blue_up:
        frames[0] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]] if at_turn else np.diag([1, -1, -1])
    return encode_cube_poses(positions, frames).reshape(CUBE_COUNT, -1)


def _late_poses(errors: tuple, *, displacement: float = 0.0) -> np.ndarray:
    positions = np.column_stack((STAGING_CENTERS, np.full(CUBE_COUNT, HALF_CUBE)))
    positions[-1, 1] += displacement
    yaw = GOAL_YAW + np.deg2rad(errors)
    frames = Rotation.from_rotvec(yaw[:, None] * [0, 0, 1]).as_matrix()
    return encode_cube_poses(positions, frames).reshape(CUBE_COUNT, -1)


class PlacementRoutingTest(TestCase):
    def test_entry_requires_predicted_place_and_a_closed_blue_up_hold(self):
        route = PlacementRouting()
        held = _poses(held=True)
        self.assertTrue(route.can_enter(0, TaskPhase.PLACE, held, PINCH, 0.25))
        self.assertFalse(route.can_enter(0, TaskPhase.PICK, held, PINCH, 0.20))
        self.assertFalse(route.can_enter(0, TaskPhase.PLACE, held, PINCH, 0.26))
        self.assertFalse(route.can_enter(0, TaskPhase.PLACE, held, PINCH + [0, 0.03, 0], 0.20))
        self.assertFalse(route.can_enter(0, TaskPhase.PLACE, _poses(held=False), PINCH, 0.20))
        self.assertFalse(
            route.can_enter(0, TaskPhase.PLACE, _poses(held=True, blue_up=False), PINCH, 0.20)
        )

    def test_placement_keeps_control_until_release_then_allows_compression(self):
        rollout = self._rollout()
        primary = self._primary(_poses(held=True))
        placement = self._specialist(2)
        staged = self._specialist(3)
        frame = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)

        def predict(jaw):
            observation = {"observation.images.overhead": frame}
            observation["observation.state"] = np.array([0, 0, 0, 0, 0, jaw], dtype=np.float32)
            return _predict_placement_handoff(
                rollout,
                [observation],
                primary,
                placement,
                1,
                3,
                staged=staged,
                staged_motions_per_query=3,
            )

        self.assertEqual(predict(0.20)[0, 0, 0], 2)
        self.assertFalse(rollout.learned_query_boundaries)
        self.assertEqual(rollout.placement_routing.started_at, 0)
        sent = placement[0].predict_motion_chunk.call_args.args[0]
        original = primary[0].predict_motion_chunk_with_routing.call_args.args[0]
        torch.testing.assert_close(
            sent["observation.images.overhead"],
            original["observation.images.overhead"],
            check_stride=True,
        )
        self.assertEqual(predict(0.30)[0, 0, 0], 2)
        rollout.steps = 45
        primary[0].poses = _poses(held=False)
        self.assertEqual(predict(0.20)[0, 0, 0], 2)
        self.assertIsNone(rollout.staged_cadence_step)
        self.assertEqual(predict(0.30)[0, 0, 0], 3)
        self.assertEqual(rollout.staged_cadence_step, 45)
        self.assertEqual(
            rollout.placement_routing.intervals,
            [{"start_step": 0, "end_step": 45, "reason": "released"}],
        )

    def test_servo_timeout_returns_to_primary_and_defers_reentry(self):
        rollout = self._rollout()
        rollout.placement_routing.started_at = 0
        rollout.steps = PLACEMENT_TICK_LIMIT - 1
        rollout.limit = 400
        rollout.history = None
        rollout._step_success = Mock(return_value=False)
        rollout.sim = SimpleNamespace(limits=np.array([[-1, 1]] * 6), step=Mock(return_value=False))
        with self.assertRaises(_PlacementTimeout):
            rollout._send(np.zeros(6))
        self.assertEqual(rollout.steps, PLACEMENT_TICK_LIMIT)

        primary = self._primary(_poses(held=True))
        placement = self._specialist(2)
        observation = {"observation.state": np.array([0, 0, 0, 0, 0, 0.2], dtype=np.float32)}
        chunks = _predict_placement_handoff(rollout, [observation], primary, placement, 1, 3)
        self.assertEqual(chunks[0, 0, 0], 1)
        self.assertTrue(rollout.learned_query_boundaries)
        self.assertIsNone(rollout.placement_routing.started_at)
        self.assertEqual(
            rollout.placement_routing.retry_at, PLACEMENT_TICK_LIMIT + PLACEMENT_RETRY_DELAY
        )
        self.assertEqual(rollout.placement_routing.report(rollout.steps)["placement_timeouts"], 1)
        placement[0].predict_motion_chunk.assert_not_called()

    def test_turn_stays_latched_during_nested_pick_and_excludes_placement(self):
        rollout = self._rollout()
        turn_route = rollout.turn_routing = TurnRouting()
        primary = self._primary(_poses(held=True, blue_up=False))
        primary[0].phase = TaskPhase.TURN
        turn, placement, staged = (self._specialist(value) for value in (2, 3, 4))

        def predict(jaw):
            observation = {"observation.state": np.array([0, 0, 0, 0, 0, jaw], dtype=np.float32)}
            return _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                placement,
                1,
                3,
                turn=turn,
                staged=staged,
                staged_motions_per_query=3,
            )[0, 0, 0]

        self.assertEqual(predict(0.20), 2)
        self.assertEqual(turn_route.started_at, 0)
        primary[0].phase = TaskPhase.PLACE
        primary[0].poses = _poses(held=True)
        self.assertEqual(predict(0.20), 2)
        placement[0].predict_motion_chunk.assert_not_called()

        rollout.steps = 80
        primary[0].phase = TaskPhase.PICK
        primary[0].poses = _poses(held=False, at_turn=True, blue_up=False)
        self.assertEqual(predict(0.30), 2)
        primary[0].poses = _poses(held=False)
        self.assertEqual(predict(0.30), 2)
        self.assertIsNone(rollout.staged_cadence_step)

        rollout.steps = 140
        primary[0].poses = _poses(held=False, at_turn=True)
        self.assertEqual(predict(0.30), 1)
        self.assertEqual(
            turn_route.report(rollout.steps)["turn_intervals"],
            [{"start_step": 0, "end_step": 140, "reason": "released"}],
        )
        primary[0].phase = TaskPhase.PLACE
        primary[0].poses = _poses(held=True)
        self.assertEqual(predict(0.20), 3)
        self.assertIsNone(turn_route.started_at)

    def test_turn_timeout_is_exact_and_blocks_immediate_reentry(self):
        rollout = self._rollout()
        turn_route = rollout.turn_routing = TurnRouting(started_at=0)
        rollout.steps = TURN_TICK_LIMIT - 1
        rollout.limit = 900
        rollout.history = None
        rollout._step_success = Mock(return_value=False)
        rollout.sim = SimpleNamespace(limits=np.array([[-1, 1]] * 6), step=Mock(return_value=False))

        with self.assertRaises(_PlacementTimeout):
            rollout._send(np.zeros(6))
        self.assertEqual(rollout.steps, TURN_TICK_LIMIT)
        primary = self._primary(_poses(held=True, blue_up=False))
        primary[0].phase = TaskPhase.TURN
        turn = self._specialist(2)
        observation = {"observation.state": np.array([0, 0, 0, 0, 0, 0.2], dtype=np.float32)}
        output = _predict_assembly_handoff(rollout, [observation], primary, None, 1, 3, turn=turn)
        self.assertEqual(output[0, 0, 0], 1)
        self.assertEqual(turn_route.retry_at, TURN_TICK_LIMIT + SPECIALIST_RETRY_DELAY)
        self.assertEqual(turn_route.report(rollout.steps)["turn_timeouts"], 1)
        turn[0].predict_motion_chunk.assert_not_called()

    def test_two_turn_actors_use_first_actor_rgb_and_stay_latched_until_blue_up(self):
        rollout = self._rollout()
        route = rollout.turn_routing = TurnRouting(second_turn_enabled=True)
        held_side = _poses(held=True, at_turn=True, blue_up=False)
        primary = self._primary(held_side)
        primary[0].phase = TaskPhase.TURN
        first, second = (self._specialist(value) for value in (2, 3))
        first[0].predict_motion_chunk_with_poses = Mock(
            return_value=(
                torch.full((1, 3, MOTION_OUTPUT_SIZE), 2),
                torch.from_numpy(_poses(held=False, at_turn=True, blue_up=False)[None]),
            )
        )

        def query(jaw):
            observation = {"observation.state": np.array([0, 0, 0, 0, 0, jaw], dtype=np.float32)}
            return _predict_assembly_handoff(
                rollout, [observation], primary, None, 1, 3, turn=first, second_turn=second
            )[0, 0, 0]

        self.assertEqual(query(0.20), 1)
        primary[0].poses = _poses(held=True, blue_up=False)
        self.assertEqual(query(0.20), 2)
        self.assertEqual(route.started_at, 0)

        primary[0].phase = TaskPhase.PICK
        primary[0].poses = _poses(held=False)
        rollout._read_pinch.return_value = np.array([0.23, 0, 0.039])
        rollout.steps = 50
        self.assertEqual(query(0.33), 2)
        first[0].predict_motion_chunk_with_poses.assert_not_called()

        rollout._read_pinch.return_value = np.array([0.23, 0, 0.041])
        rollout.steps = 60
        self.assertEqual(query(0.33), 3)
        self.assertEqual(route.second_turn_step, 60)
        first[0].predict_motion_chunk_with_poses.assert_called_once()
        self.assertEqual(query(0.20), 3)

        rollout._read_pinch.return_value = PINCH
        primary[0].poses = _poses(held=False, at_turn=True)
        rollout.steps = 140
        self.assertEqual(query(0.33), 1)
        self.assertIsNone(route.second_turn_step)
        self.assertEqual(
            route.report(rollout.steps)["turn_intervals"],
            [{"start_step": 0, "end_step": 140, "reason": "released", "second_turn_step": 60}],
        )

    def test_two_turn_handoff_gate_rejects_side_cubes_away_from_station_or_rest(self):
        route = TurnRouting(second_turn_enabled=True)
        stationary_side = _poses(held=False, at_turn=True, blue_up=False)
        self.assertTrue(route.side_released(stationary_side, PINCH, 0.28))
        self.assertFalse(route.side_released(stationary_side, PINCH, 0.27))
        self.assertFalse(route.side_released(_poses(held=False, at_turn=True), PINCH, 0.28))
        for coordinate, offset in ((0, 0.19), (2, 0.09)):
            poses = stationary_side.copy()
            poses[0, coordinate] += offset
            self.assertFalse(route.side_released(poses, PINCH, 0.28))

    def test_turn_observer_only_replaces_eligible_entry_pose(self):
        rollout = self._rollout()
        route = rollout.turn_routing = TurnRouting(second_turn_enabled=True)
        held_side = _poses(held=True, at_turn=True, blue_up=False)
        primary = self._primary(held_side)
        primary[0].phase = TaskPhase.PICK
        first, second = (self._specialist(value) for value in (2, 3))
        at_station = _poses(held=False, at_turn=True)
        first[0].predict_motion_chunk_with_poses = Mock(
            return_value=(
                torch.full((1, 3, MOTION_OUTPUT_SIZE), 2),
                torch.from_numpy(at_station[None]),
            )
        )
        observer = Mock(return_value=_poses(held=True, blue_up=False))
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        def query(jaw):
            observation = {
                "observation.images.overhead": frame,
                "observation.state": np.array([0, 0, 0, 0, 0, jaw], dtype=np.float32),
            }
            return _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                None,
                1,
                3,
                turn=first,
                second_turn=second,
                turn_observer=observer,
            )[0, 0, 0]

        self.assertEqual(query(0.20), 1)
        primary[0].phase = TaskPhase.TURN
        self.assertEqual(query(0.33), 1)
        rollout._read_pinch.return_value = np.array([0.23, 0, 0.034])
        self.assertEqual(query(0.20), 1)
        rollout._read_pinch.return_value = PINCH
        route.retry_at = 10
        self.assertEqual(query(0.20), 1)
        observer.assert_not_called()

        rollout.steps = 10
        self.assertEqual(query(0.20), 2)
        self.assertEqual(route.started_at, 10)
        self.assertEqual(query(0.20), 2)
        seen = observer.call_args.args[0][0]
        self.assertIs(seen["observation.images.overhead"], frame)
        self.assertEqual(set(seen), {"observation.images.overhead", "observation.state"})

        rollout.steps = 60
        primary[0].phase = TaskPhase.PICK
        primary[0].poses = at_station
        self.assertEqual(query(0.33), 1)
        self.assertIsNone(route.started_at)
        observer.assert_called_once()
        second[0].predict_motion_chunk.assert_not_called()

    def test_turn_classifier_is_thresholded_and_replaces_only_eligible_entry(self):
        rollout = self._rollout()
        route = rollout.turn_routing = TurnRouting(second_turn_enabled=True)
        primary = self._primary(_poses(held=True, blue_up=False), joint_target_head=True)
        primary[0].phase = TaskPhase.PICK
        first, second = (self._specialist(value) for value in (2, 3))
        scores = Mock(side_effect=[np.array([0.06, 0, 0, 0.94]), np.array([0.05, 0, 0, 0.95])])
        with patch("so101_diamond.held_orientation.load_held_orientation", return_value=scores):
            classifier = _load_turn_classifier("held.safetensors", "cpu", 0.95)
        observer = Mock(return_value=primary[0].poses)
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        def query(jaw):
            observation = {
                "observation.images.overhead": frame,
                "observation.state": np.array([0, 0, 0, 0, 0, jaw], dtype=np.float32),
            }
            commands = _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                None,
                1,
                3,
                turn=first,
                second_turn=second,
                turn_observer=observer,
                turn_classifier=classifier,
            )
            actor = commands[0, 0, 0]
            expected_width = MOTION_OUTPUT_SIZE + (JOINT_TARGET_SIZE if actor == 1 else 0)
            self.assertEqual(commands.shape[-1], expected_width)
            return actor

        self.assertEqual(query(0.20), 1)
        primary[0].phase = TaskPhase.TURN
        self.assertEqual(query(0.33), 1)
        rollout._read_pinch.return_value = np.array([0.23, 0, 0.034])
        self.assertEqual(query(0.20), 1)
        rollout._read_pinch.return_value = PINCH
        route.retry_at = 10
        self.assertEqual(query(0.20), 1)
        scores.assert_not_called()

        rollout.steps = 10
        self.assertEqual(query(0.20), 1)
        primary[0].poses = _poses(held=True, at_turn=True, blue_up=False)
        self.assertEqual(query(0.20), 2)
        self.assertEqual(route.started_at, 10)
        self.assertEqual(query(0.20), 2)
        self.assertEqual(scores.call_count, 2)
        self.assertIs(scores.call_args.args[0]["observation.images.overhead"], frame)
        self.assertEqual(
            primary[0].predict_motion_chunk_with_routing.call_args.kwargs,
            {"with_joint_fallback": True},
        )
        observer.assert_not_called()
        second[0].predict_motion_chunk.assert_not_called()

    def test_late_assembly_requires_three_staged_cubes_and_clearance(self):
        route = LateAssemblyRouting()
        poses = _late_poses((0, -6, 10, -90), displacement=0.019)[[2, 0, 3, 1]]
        self.assertTrue(route.can_enter(0, poses, PINCH, 0.33))
        self.assertFalse(route.can_enter(0, poses, PINCH, 0.25))
        self.assertFalse(route.can_enter(0, poses, PINCH - [0, 0, 0.04], 0.33))
        for errors, distance in (
            ((0, 0, 0, 0), 0),
            ((0, 0, 50, 90), 0),
            ((0, 0, 0, 19), 0),
            ((0, 0, 0, 90), 0.021),
        ):
            self.assertFalse(
                route.can_enter(0, _late_poses(errors, displacement=distance), PINCH, 0.33)
            )

    def test_late_assembly_latches_until_rgb_staging_or_timeout(self):
        rollout = self._rollout()
        route = rollout.late_assembly_routing = LateAssemblyRouting()
        rollout.staged_yaw_tolerance_deg = 18
        primary = self._primary(_late_poses((0, 0, 0, 90)))
        late = self._specialist(2)
        staged = self._specialist(3)
        joints = np.array([0, 0, 0, 0, 0, 0.33], dtype=np.float32)

        def query():
            return _predict_assembly_handoff(
                rollout,
                [{"observation.state": joints}],
                primary,
                None,
                1,
                3,
                late_assembly=late,
                staged=staged,
                staged_motions_per_query=3,
            )[0, 0, 0]

        self.assertEqual(query(), 2)
        primary[0].poses = _poses(held=True)
        rollout.steps = 80
        joints[-1] = 0.20
        self.assertEqual(query(), 2)
        primary[0].poses = _late_poses((0, 0, 0, 0))
        rollout.steps = 160
        self.assertEqual(query(), 3)
        self.assertEqual(route.intervals, [{"start_step": 0, "end_step": 160, "reason": "staged"}])

        joints[-1] = 0.33
        primary[0].poses = _late_poses((0, 0, 0, -90))
        rollout.staged_cadence_step = None
        self.assertEqual(query(), 2)
        rollout.limit = 1800
        rollout.history = None
        rollout._step_success = Mock(return_value=False)
        rollout.sim = SimpleNamespace(limits=np.array([[-1, 1]] * 6), step=Mock(return_value=False))
        rollout.steps += LATE_ASSEMBLY_TICK_LIMIT - 1
        with self.assertRaises(_PlacementTimeout):
            rollout._send(np.zeros(6))
        self.assertEqual(query(), 1)
        self.assertEqual(route.retry_at, rollout.steps + SPECIALIST_RETRY_DELAY)
        self.assertEqual(route.report(rollout.steps)["late_assembly_timeouts"], 1)

    def test_general_recovery_counts_distinct_rgb_slots_and_resets_stall_clock(self):
        poses = _late_poses((0, 0, 0, 90))
        poses[2] = poses[1]
        poses[3, 2] += 0.5
        self.assertEqual(estimated_staged_count(poses), 2)
        poses[3] = np.nan
        self.assertEqual(estimated_staged_count(poses), 2)

        route = AssemblyRecoveryRouting()
        self.assertEqual(route.observe_progress(100, poses), 2)
        self.assertEqual(route.observe_progress(200, poses), 2)
        stalled = 100 + ASSEMBLY_RECOVERY_STALL_TICKS
        self.assertIsNone(route.trigger(stalled - 1))
        self.assertEqual(route.trigger(stalled), "stalled")
        route.start(stalled, "stalled")
        timeout = stalled + ASSEMBLY_RECOVERY_TICK_LIMIT
        self.assertFalse(route.timed_out(timeout - 1))
        self.assertTrue(route.timed_out(timeout))
        route.finish(timeout, "timeout")
        self.assertIsNone(route.trigger(timeout + ASSEMBLY_RECOVERY_STALL_TICKS - 1))
        for _ in range(3):
            route.record_motion(rejected=True)
        retry_at = timeout + SPECIALIST_RETRY_DELAY
        self.assertIsNone(route.trigger(retry_at))
        route.record_motion(rejected=True)
        self.assertIsNone(route.trigger(retry_at - 1))
        self.assertEqual(route.trigger(retry_at), "rejections")
        route.record_motion(rejected=False)
        self.assertIsNone(route.trigger(retry_at))

    def test_midpoint_recovery_requires_released_stall_and_returns_at_a_slot_gain(self):
        rollout = self._rollout()
        route = rollout.midpoint_recovery_routing = MidpointRecoveryRouting()
        primary = self._primary(_late_poses((0, 90, 90, 90)))
        midpoint = self._specialist(2, count=1)

        def predict(step, jaw=0.33):
            rollout.steps = step
            observation = {"observation.state": np.array([0, 0, 0, 0, 0, jaw], dtype=np.float32)}
            return _predict_assembly_handoff(
                rollout, [observation], primary, None, 1, 3, midpoint_recovery=midpoint
            )[0, 0, 0]

        self.assertEqual(predict(0), 1)
        self.assertEqual(predict(1), 1)
        self.assertEqual(predict(ASSEMBLY_RECOVERY_STALL_TICKS), 1)
        first_eligible = ASSEMBLY_RECOVERY_STALL_TICKS + 1
        self.assertEqual(predict(first_eligible, jaw=0.24), 1)
        self.assertEqual(predict(first_eligible + 1), 1)
        self.assertEqual(predict(first_eligible + 1), 1)
        self.assertEqual(predict(first_eligible + 2), 2)
        self.assertEqual(route.entry_slots, frozenset({0}))

        primary[0].poses = _late_poses((90, 0, 90, 90))
        self.assertEqual(predict(520), 2)
        self.assertEqual(predict(521), 2)

        primary[0].poses = _late_poses((0, 0, 90, 90))
        self.assertEqual(predict(530), 2)
        self.assertEqual(predict(531, jaw=0.23), 2)
        self.assertEqual(predict(532), 2)
        self.assertEqual(predict(533), 1)
        self.assertEqual(
            route.report(534)["midpoint_recovery_intervals"],
            [
                {
                    "start_step": first_eligible + 2,
                    "end_step": 533,
                    "reason": "slot_gain",
                    "entry_slots": [0],
                    "last_confirmed_slots": [0, 1],
                }
            ],
        )

    def test_midpoint_stall_override_keeps_original_broad_stall_timer(self):
        occupied = frozenset({0})
        midpoint = MidpointRecoveryRouting(last_progress_at=10, stall_ticks=350)
        default = MidpointRecoveryRouting(last_progress_at=10)
        broad = AssemblyRecoveryRouting(last_progress_at=10)
        self.assertFalse(midpoint.can_enter(359, occupied))
        self.assertTrue(midpoint.can_enter(360, occupied))
        self.assertFalse(midpoint.can_enter(360, None))
        self.assertFalse(default.can_enter(360, occupied))
        self.assertIsNone(broad.trigger(360))
        self.assertEqual(broad.trigger(510), "stalled")

    def test_midpoint_duration_overrides_the_servo_deadline_without_changing_default(self):
        default = MidpointRecoveryRouting(started_at=5)
        extended = MidpointRecoveryRouting(started_at=5, tick_limit=800)
        self.assertTrue(default.timed_out(5 + MIDPOINT_RECOVERY_TICK_LIMIT))
        self.assertFalse(extended.timed_out(804))
        self.assertTrue(extended.timed_out(805))
        with (
            patch("so101_diamond.macro_rollout._load_act") as load,
            self.assertRaisesRegex(ValueError, "Midpoint recovery ticks must be positive"),
        ):
            evaluate_macro(
                "primary",
                "cpu",
                "mixed",
                range(1),
                2400,
                midpoint_recovery_checkpoint="midpoint",
                midpoint_recovery_ticks=0,
            )
        load.assert_not_called()

    def test_midpoint_staging_audit_scores_supported_released_slots_only(self):
        rollout = self._rollout()
        route = rollout.midpoint_recovery_routing = MidpointRecoveryRouting()
        rollout.midpoint_staging_scores = {}
        velocity = np.zeros(6 * CUBE_COUNT)
        velocity[12] = 0.02
        rollout.sim = SimpleNamespace(
            cubes=[1, 2, 3, 4],
            cube_joints=[SimpleNamespace(dofadr=[i * 6]) for i in range(CUBE_COUNT)],
            data=SimpleNamespace(qvel=velocity),
        )
        route.start(50, frozenset({0, 1}))
        seated = np.eye(CUBE_COUNT, dtype=bool)
        with patch(
            "so101_diamond.held_placement_eval._cube_contacts",
            side_effect=[({1, 2, 3}, {2}), ({1, 2, 3, 4}, {4}), ({1}, set())],
        ):
            rollout._score_midpoint_staging(seated)
            velocity.fill(0)
            rollout._score_midpoint_staging(seated)
            rollout._score_midpoint_staging(seated)
        route.finish(80, "slot_gain")
        rollout.steps = 80
        interval = rollout.midpoint_recovery_report()["midpoint_recovery_intervals"][0]
        self.assertEqual(interval["entry_slots"], [0, 1])
        self.assertEqual(interval["physics_released_staged_at_start"], 1)
        self.assertEqual(interval["physics_peak_released_staged"], 3)
        np.testing.assert_array_equal(seated, np.eye(CUBE_COUNT, dtype=bool))

    def test_midpoint_confirm_gap_adds_only_matching_distinct_clear_reads(self):
        poses = _late_poses((0, 90, 90, 90))
        occupied = frozenset({0})
        start = ASSEMBLY_RECOVERY_STALL_TICKS
        for gap in (0, 50):
            with self.subTest(gap=gap):
                route = MidpointRecoveryRouting(confirm_gap_ticks=gap, confirmed_slots=occupied)
                self.assertIsNone(route.observe(start, poses, PINCH, 0.33))
                self.assertIsNone(route.observe(start, poses, PINCH, 0.33))
                self.assertIsNone(route.observe(start + 20, poses, PINCH, 0.23))
                slots = route.observe(start + 50, poses, PINCH, 0.33)
                if gap:
                    self.assertEqual(slots, occupied)
                    self.assertTrue(route.can_enter(start + 50, slots))
                    route.start(start + 50, slots)
                else:
                    self.assertIsNone(slots)
                diagnostics = route.report(start + 51)["midpoint_recovery_confirmation"]
                self.assertEqual(
                    diagnostics,
                    {
                        "clear_reads": 3,
                        "blocked_reads": 1,
                        "specialist_vetoes": 0,
                        "gap_confirmations": int(bool(gap)),
                        "gap_handoffs": int(bool(gap)),
                    },
                )

    def test_midpoint_confirm_gap_discards_expired_ambiguous_changed_held_and_vetoed_reads(self):
        poses = _late_poses((0, 90, 90, 90))
        ambiguous = poses.copy()
        ambiguous[1, :3] = poses[0, :3]
        held = poses.copy()
        held[1, :3] = _poses(held=True)[0, :3]
        changed = _late_poses((90, 0, 90, 90))
        nonfinite = poses.copy()
        nonfinite[1, 0] = np.nan
        cases = {
            "expired": (poses, 52),
            "ambiguous": (ambiguous, 40),
            "changed": (changed, 40),
            "held": (held, 40),
            "invalid": (nonfinite, 40),
            "specialist": (poses, 40),
        }
        for reason, (interim, end) in cases.items():
            with self.subTest(reason=reason):
                route = MidpointRecoveryRouting(confirm_gap_ticks=50)
                self.assertIsNone(route.observe(1, poses, PINCH, 0.33))
                self.assertIsNone(route.observe(20, interim, PINCH, 0.20))
                if reason == "specialist":
                    route.veto_specialist()
                self.assertIsNone(route.observe(end, poses, PINCH, 0.33))
                self.assertEqual(route.gap_confirmations, 0)

    def test_rejects_midpoint_gap_above_50_before_loading_a_checkpoint(self):
        with (
            patch("so101_diamond.macro_rollout._load_act") as load,
            self.assertRaisesRegex(ValueError, "Midpoint confirmation gap"),
        ):
            evaluate_macro(
                "primary",
                "cpu",
                "mixed",
                range(1),
                2400,
                midpoint_recovery_checkpoint="midpoint",
                midpoint_confirm_gap_ticks=51,
            )
        load.assert_not_called()

    def test_midpoint_intercepts_pending_rejections_and_consumes_the_broad_streak(self):
        rollout = self._rollout()
        midpoint_route = rollout.midpoint_recovery_routing = MidpointRecoveryRouting(
            intercept_rejections=True
        )
        broad = rollout.assembly_recovery_routing = AssemblyRecoveryRouting()
        primary = self._primary(_late_poses((0, 0, 90, 90)))
        midpoint, broad_actor = (self._specialist(value, count=1) for value in (2, 3))
        observation = {"observation.state": np.array([0, 0, 0, 0, 0, 0.33], dtype=np.float32)}

        def predict(step):
            rollout.steps = step
            return _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                None,
                1,
                3,
                assembly_recovery=broad_actor,
                assembly_recovery_motions_per_query=1,
                midpoint_recovery=midpoint,
            )[0, 0, 0]

        self.assertEqual(predict(10), 1)
        broad.rejection_streak = ASSEMBLY_RECOVERY_REJECTIONS
        self.assertEqual(predict(11), 2)
        self.assertEqual(midpoint_route.started_at, 11)
        self.assertEqual(midpoint_route.entry_slots, frozenset({0, 1}))
        self.assertEqual(broad.rejection_streak, 0)
        self.assertIsNone(broad.started_at)

        primary[0].poses = _late_poses((0, 0, 0, 90))
        self.assertEqual(predict(12), 2)
        self.assertEqual(predict(13), 1)
        self.assertEqual(predict(14), 1)
        report = midpoint_route.report(14)
        self.assertEqual(report["midpoint_recovery_rejection_triggers"], 1)
        self.assertEqual(report["midpoint_recovery_rejection_entries"], 1)
        self.assertEqual(report["midpoint_recovery_intervals"][0]["trigger"], "rejections")
        self.assertEqual(report["midpoint_recovery_intervals"][0]["reason"], "slot_gain")
        broad_actor[0].predict_motion_chunk.assert_not_called()

    def test_midpoint_intercept_preserves_broad_for_unconfirmed_or_disabled_entries(self):
        clear = _late_poses((0, 90, 90, 90))
        ambiguous = clear.copy()
        ambiguous[1, :3] = clear[0, :3]
        held = clear.copy()
        held[1, :3] = _poses(held=True)[0, :3]
        tests = (
            ("disabled", False, clear, clear, 21),
            ("same-tick", True, clear, clear, 20),
            ("ambiguous-first", True, ambiguous, clear, 21),
            ("ambiguous-current", True, clear, ambiguous, 21),
            ("held-current", True, clear, held, 21),
        )
        observation = {"observation.state": np.array([0, 0, 0, 0, 0, 0.33], dtype=np.float32)}

        def predict(step, rollout, primary, midpoint, broad_actor):
            rollout.steps = step
            return _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                None,
                1,
                3,
                assembly_recovery=broad_actor,
                assembly_recovery_motions_per_query=1,
                midpoint_recovery=midpoint,
            )[0, 0, 0]

        for name, enabled, first, current, next_step in tests:
            with self.subTest(name=name):
                rollout = self._rollout()
                route = rollout.midpoint_recovery_routing = MidpointRecoveryRouting(
                    intercept_rejections=enabled
                )
                broad = rollout.assembly_recovery_routing = AssemblyRecoveryRouting()
                primary = self._primary(first)
                midpoint, broad_actor = (self._specialist(value, count=1) for value in (2, 3))

                routing = rollout, primary, midpoint, broad_actor
                self.assertEqual(predict(20, *routing), 1)
                primary[0].poses = current
                broad.rejection_streak = ASSEMBLY_RECOVERY_REJECTIONS
                self.assertEqual(predict(next_step, *routing), 3)
                self.assertEqual(broad.started_at, next_step)
                self.assertIsNone(route.started_at)
                self.assertEqual(route.rejection_triggers, int(enabled))
                self.assertEqual(route.rejection_entries, 0)
                midpoint[0].predict_motion_chunk.assert_not_called()

    def test_midpoint_exit_pose_head_reuses_commands_and_does_not_choose_the_entry(self):
        rollout = self._rollout()
        route = rollout.midpoint_recovery_routing = MidpointRecoveryRouting(
            use_midpoint_exit_poses=True
        )
        primary = self._primary(_late_poses((0, 90, 90, 90)))
        midpoint = self._specialist(2, count=1)
        specialist_poses = torch.from_numpy(_late_poses((0, 0, 90, 90))[None])
        midpoint[0].predict_motion_chunk_with_poses = Mock(
            return_value=(torch.full((1, 1, MOTION_OUTPUT_SIZE), 2), specialist_poses)
        )

        def predict(step, jaw=0.33):
            rollout.steps = step
            observation = {"observation.state": np.array([0, 0, 0, 0, 0, jaw], dtype=np.float32)}
            return _predict_assembly_handoff(
                rollout, [observation], primary, None, 1, 3, midpoint_recovery=midpoint
            )[0, 0, 0]

        self.assertEqual(predict(10), 1)
        self.assertEqual(predict(11), 1)
        self.assertEqual(predict(11 + ASSEMBLY_RECOVERY_STALL_TICKS), 2)
        self.assertEqual(route.entry_slots, frozenset({0}))
        midpoint[0].predict_motion_chunk_with_poses.assert_not_called()

        self.assertEqual(predict(512, jaw=0.20), 2)
        self.assertEqual(predict(513), 2)
        self.assertEqual(predict(514), 1)
        midpoint[0].predict_motion_chunk.assert_called_once()
        self.assertEqual(midpoint[0].predict_motion_chunk_with_poses.call_count, 3)
        interval = route.intervals[-1]
        self.assertEqual(interval["reason"], "slot_gain")
        self.assertEqual(interval["last_confirmed_slots"], [0])
        self.assertEqual(interval["exit_pose_head"], "midpoint")
        self.assertEqual(interval["last_exit_confirmed_slots"], [0, 1])

    def test_midpoint_yields_to_compression_on_first_clear_staged_query(self):
        rollout = self._rollout()
        route = rollout.midpoint_recovery_routing = MidpointRecoveryRouting(
            use_midpoint_exit_poses=True
        )
        route.start(500, frozenset({0, 1}))
        rollout.staged_handoff = {}
        rollout._check_staged_release = Mock(side_effect=[False, True])
        rollout.use_staged_cadence = Mock(wraps=rollout.use_staged_cadence)
        primary = self._primary(_late_poses((0, 0, 0, 0)))
        midpoint, compression = self._specialist(2, count=1), self._specialist(3)
        midpoint[0].predict_motion_chunk_with_poses = Mock(
            return_value=(
                torch.full((1, 1, MOTION_OUTPUT_SIZE), 2),
                torch.from_numpy(_late_poses((0, 0, 90, 90))[None]),
            )
        )

        def predict(step, jaw):
            rollout.steps = step
            observation = {"observation.state": np.array([0, 0, 0, 0, 0, jaw], dtype=np.float32)}
            return _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                None,
                1,
                3,
                midpoint_recovery=midpoint,
                staged=compression,
                staged_motions_per_query=3,
            )[0, 0, 0]

        self.assertEqual(predict(520, 0.20), 2)
        self.assertIsNone(rollout.staged_cadence_step)
        self.assertEqual(rollout.use_staged_cadence.call_count, 1)
        self.assertEqual(predict(530, 0.33), 3)
        self.assertEqual(rollout.staged_cadence_step, 530)
        self.assertEqual(rollout.use_staged_cadence.call_count, 2)
        self.assertIsNone(route.started_at)
        self.assertEqual(route.intervals[-1]["reason"], "staged")
        midpoint[0].predict_motion_chunk.assert_not_called()
        midpoint[0].predict_motion_chunk_with_poses.assert_called_once()
        compression[0].predict_motion_chunk.assert_called_once()

    def test_midpoint_recovery_is_lower_priority_and_times_out_at_a_servo_tick(self):
        rollout = self._rollout()
        route = rollout.midpoint_recovery_routing = MidpointRecoveryRouting(
            intercept_rejections=True,
            previous_slots=frozenset({0}),
            previous_step=499,
            confirmed_slots=frozenset({0}),
        )
        earlier = rollout.assembly_recovery_routing = AssemblyRecoveryRouting(started_at=400)
        rollout.steps = 510
        primary = self._primary(_late_poses((0, 90, 90, 90)))
        midpoint, old_recovery = (self._specialist(i, count=1) for i in (2, 3))
        observation = {"observation.state": np.array([0, 0, 0, 0, 0, 0.33], dtype=np.float32)}
        selected = _predict_assembly_handoff(
            rollout,
            [observation],
            primary,
            None,
            1,
            3,
            assembly_recovery=old_recovery,
            assembly_recovery_motions_per_query=1,
            midpoint_recovery=midpoint,
        )
        self.assertEqual(selected[0, 0, 0], 3)
        self.assertIsNone(route.started_at)
        midpoint[0].predict_motion_chunk.assert_not_called()

        earlier.started_at = None
        route.start(510, frozenset({0}))
        deadline = 510 + MIDPOINT_RECOVERY_TICK_LIMIT
        rollout.steps = deadline - 1
        rollout.limit = deadline + 30
        rollout.history = None
        rollout._step_success = Mock(return_value=False)
        rollout.sim = SimpleNamespace(limits=np.array([[-1, 1]] * 6), step=Mock(return_value=False))
        with self.assertRaises(_PlacementTimeout):
            rollout._send(np.zeros(6))
        self.assertEqual(rollout.steps, deadline)
        selected = _predict_assembly_handoff(
            rollout, [observation], primary, None, 1, 3, midpoint_recovery=midpoint
        )
        self.assertEqual(selected[0, 0, 0], 1)
        self.assertEqual(route.report(deadline)["midpoint_recovery_timeouts"], 1)

    def test_early_stall_recovery_requires_an_assembly_recovery_checkpoint(self):
        with (
            patch("so101_diamond.macro_rollout._load_act") as load,
            self.assertRaisesRegex(ValueError, "requires an assembly-recovery checkpoint"),
        ):
            evaluate_macro(
                "primary",
                "cpu",
                "mixed",
                range(1),
                2400,
                assembly_recovery_before_first_stage=True,
            )
        load.assert_not_called()

    def test_early_stall_recovery_keeps_rejections_after_first_rgb_stage(self):
        route = AssemblyRecoveryRouting(stall_before_first_stage=True)
        stalled = ASSEMBLY_RECOVERY_STALL_TICKS
        self.assertIsNone(route.trigger(stalled - 1))
        self.assertEqual(route.trigger(stalled), "stalled")
        route.start(stalled, "stalled")
        self.assertEqual(route.observe_progress(stalled + 1, _late_poses((0, 90, 90, 90))), 1)
        self.assertEqual(route.started_at, stalled)
        timeout = stalled + ASSEMBLY_RECOVERY_TICK_LIMIT
        route.finish(timeout, "timeout")
        self.assertEqual(route.observe_progress(timeout, _late_poses((90, 90, 90, 90))), 0)
        self.assertEqual(route.peak_staged, 1)
        stalled_again = timeout + ASSEMBLY_RECOVERY_STALL_TICKS
        self.assertIsNone(route.trigger(stalled_again))
        for _ in range(ASSEMBLY_RECOVERY_REJECTIONS):
            route.record_motion(rejected=True)
        self.assertEqual(route.trigger(stalled_again), "rejections")

    def test_general_recovery_defers_to_first_lift_and_exits_to_compression(self):
        rollout = self._rollout()
        route = rollout.assembly_recovery_routing = AssemblyRecoveryRouting(rejection_streak=4)
        lift_route = rollout.lift_recovery_routing = LiftRecoveryRouting(rejection_streak=4)
        rollout.staged_yaw_tolerance_deg = 18
        primary = self._primary(_late_poses((0, 0, 0, 90)))
        lift, recovery, compression = (self._specialist(value) for value in (2, 3, 4))
        observation = {"observation.state": np.array([0, 0, 0, 0, 0, 0.33], dtype=np.float32)}

        def query():
            return _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                None,
                1,
                3,
                lift_recovery=lift,
                lift_recovery_motions_per_query=3,
                assembly_recovery=recovery,
                staged=compression,
                staged_motions_per_query=3,
            )[0, 0, 0]

        self.assertEqual(query(), 2)
        self.assertIsNone(route.started_at)
        rollout.steps = 120
        lift_route.first_rgb_lift_step = rollout.steps
        lift_route.finish(rollout.steps, "lifted")
        self.assertEqual(query(), 3)
        self.assertEqual(route.started_at, 120)
        rollout.steps = 180
        primary[0].poses = _poses(held=True)
        self.assertEqual(query(), 3)
        rollout.steps = 280
        primary[0].poses = _late_poses((0, 0, 0, 0))
        self.assertEqual(query(), 4)
        self.assertEqual(
            route.report(rollout.steps)["assembly_recovery_intervals"],
            [{"start_step": 120, "end_step": 280, "reason": "staged", "trigger": "rejections"}],
        )

    def test_first_lift_recovery_requires_consecutive_rejections_and_exits_once(self):
        rollout = self._rollout()
        route = rollout.lift_recovery_routing = LiftRecoveryRouting()
        rollout.macros = rollout.controller_failures = 0
        rollout._send = Mock()
        rollout.last_command = np.zeros(6)
        failure = MotionFailure("unreachable")
        rollout._execute = Mock(side_effect=[failure, failure, failure, None] + [failure] * 4)
        for _ in range(3):
            rollout.run_motion(np.zeros(MOTION_OUTPUT_SIZE))
        self.assertFalse(route.can_enter(0))
        rollout.run_motion(np.zeros(MOTION_OUTPUT_SIZE))
        self.assertEqual(route.rejection_streak, 0)
        for _ in range(4):
            rollout.run_motion(np.zeros(MOTION_OUTPUT_SIZE))

        primary = self._primary(_poses(held=False))
        recovery = self._specialist(2, count=6)
        observation = {"observation.state": np.array([0, 0, 0, 0, 0, 0.2], dtype=np.float32)}

        def query():
            return _predict_assembly_handoff(
                rollout, [observation], primary, None, 1, 3, lift_recovery=recovery
            )

        self.assertEqual(query()[0, 0, 0], 2)
        self.assertEqual(route.started_at, 0)
        primary[0].predict_motion_chunk_with_routing.assert_not_called()
        self.assertEqual(query()[0, 0, 0], 2)
        primary[0].poses = _poses(held=True, blue_up=False)
        rollout.steps = 90
        self.assertEqual(query()[0, 0, 0], 1)
        self.assertEqual(route.first_rgb_lift_step, 90)
        self.assertEqual(route.intervals, [{"start_step": 0, "end_step": 90, "reason": "lifted"}])
        primary[0].poses = _poses(held=False)
        for _ in range(6):
            route.record_motion(rejected=True)
        self.assertEqual(query()[0, 0, 0], 1)

    def test_first_lift_crossing_refreshes_before_the_timeout_and_timeout_has_cooldown(self):
        rollout = self._rollout()
        route = rollout.lift_recovery_routing = LiftRecoveryRouting()
        route.start(0, 0.054)
        rollout.limit = 900
        rollout.history = None
        rollout._step_success = Mock(return_value=False)
        q = np.array([0, 0, 0, 0, 0, 0.2], dtype=np.float32)
        rollout.sim = SimpleNamespace(
            limits=np.array([[-1, 1]] * 6), state=q, step=Mock(return_value=False)
        )
        with self.assertRaises(_SpecialistRefresh):
            rollout._send(np.zeros(6))
        self.assertEqual(route.height_refreshes, 1)
        self.assertIsNone(route.first_rgb_lift_step)
        rollout._send(np.zeros(6))
        rollout.steps = LIFT_RECOVERY_TICK_LIMIT - 1
        with self.assertRaises(_PlacementTimeout):
            rollout._send(np.zeros(6))

        primary = self._primary(_poses(held=False))
        recovery = self._specialist(2, count=6)
        observation = {"observation.state": q}
        chunks = _predict_assembly_handoff(
            rollout, [observation], primary, None, 1, 3, lift_recovery=recovery
        )
        self.assertEqual(chunks[0, 0, 0], 1)
        self.assertEqual(route.retry_at, LIFT_RECOVERY_TICK_LIMIT + SPECIALIST_RETRY_DELAY)
        self.assertEqual(route.report(rollout.steps)["lift_recovery_timeouts"], 1)

    def test_observer_confirms_only_eligible_active_recovery_and_uses_primary_for_staging(self):
        rollout = self._rollout()
        route = rollout.lift_recovery_routing = LiftRecoveryRouting(rejection_streak=4)
        primary = self._primary(_poses(held=False, at_turn=True))
        recovery = self._specialist(2, count=6)
        compression = self._specialist(3)
        observer = Mock(side_effect=[_poses(held=False), _poses(held=True)])

        def query(jaw):
            observation = {"observation.state": np.array([0, 0, 0, 0, 0, jaw], dtype=np.float32)}
            return _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                None,
                1,
                3,
                lift_recovery=recovery,
                lift_observer=observer,
                staged=compression,
                staged_motions_per_query=3,
            )[0, 0, 0]

        self.assertEqual(query(0.2), 2)
        self.assertEqual(query(0.31), 2)
        observer.assert_not_called()
        self.assertEqual(query(0.2), 2)
        self.assertEqual(primary[0].predict_motion_chunk_with_poses.call_count, 1)

        primary[0].poses = _poses(held=False)
        rollout.steps = 60
        self.assertEqual(query(0.2), 3)
        self.assertEqual(route.first_rgb_lift_step, 60)
        self.assertEqual(rollout.staged_cadence_step, 60)
        self.assertEqual(observer.call_count, 2)
        self.assertEqual(primary[0].predict_motion_chunk_with_poses.call_count, 2)

    def test_reset_lift_classifier_requires_raised_closed_pinch_and_confidence(self):
        rollout = self._rollout()
        route = rollout.lift_recovery_routing = LiftRecoveryRouting(start_at_reset=True)
        primary = self._primary(_poses(held=False, at_turn=True))
        recovery = self._specialist(2, count=6)
        scores = Mock(
            side_effect=[np.array([0.051, 0.949, 0, 0]), np.array([0.05, 0.30, 0.30, 0.35])]
        )
        with patch("so101_diamond.held_orientation.load_held_orientation", return_value=scores):
            classifier = _load_lift_hold_classifier("held.safetensors", "cpu")

        def query(step, height, jaw):
            rollout.steps = step
            rollout._read_pinch.return_value = np.array([0.23, 0.0, height])
            observation = {"observation.state": np.array([0, 0, 0, 0, 0, jaw])}
            return _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                None,
                1,
                3,
                lift_recovery=recovery,
                lift_hold_classifier=classifier,
            )[0, 0, 0]

        self.assertEqual(query(0, 0.030, 0.40), 2)
        self.assertEqual(route.started_at, 0)
        self.assertEqual(query(40, 0.0549, 0.25), 2)
        self.assertEqual(query(50, 0.055, 0.2501), 2)
        scores.assert_not_called()
        self.assertEqual(query(60, 0.055, 0.25), 2)
        primary[0].predict_motion_chunk_with_poses.assert_called_once()
        self.assertEqual(query(70, 0.055, 0.25), 1)
        self.assertEqual(route.first_rgb_lift_step, 70)
        self.assertEqual(route.intervals, [{"start_step": 0, "end_step": 70, "reason": "lifted"}])
        self.assertEqual(query(80, 0.055, 0.25), 1)
        self.assertEqual(scores.call_count, 2)

    def test_calibrated_lift_checks_height_and_rejects_empty_or_open_jaw_angles(self):
        rollout = self._rollout()
        route = rollout.lift_recovery_routing = LiftRecoveryRouting(calibrated_handoff=True)
        route.start(0, 0.050)
        primary = self._primary(_poses(held=False))
        recovery = self._specialist(2, count=6)
        classifier = Mock(side_effect=[False, True])

        def query(step, height, jaw):
            rollout.steps = step
            rollout._read_pinch.return_value = np.array([0.23, 0.0, height])
            observation = {"observation.state": np.array([0, 0, 0, 0, 0, jaw])}
            return _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                None,
                1,
                3,
                lift_recovery=recovery,
                lift_hold_classifier=classifier,
            )[0, 0, 0]

        self.assertEqual(query(20, 0.060, 0.230), 2)
        self.assertEqual(query(40, 0.079, 0.103), 2)
        self.assertEqual(query(60, 0.079, 0.421), 2)
        classifier.assert_not_called()
        self.assertEqual(query(80, 0.065, 0.14), 2)
        self.assertEqual(query(100, 0.079, 0.415), 1)
        self.assertEqual(classifier.call_count, 2)
        self.assertEqual(route.first_rgb_lift_step, 100)
        self.assertEqual(route.intervals, [{"start_step": 0, "end_step": 100, "reason": "lifted"}])

    def test_calibrated_lift_refreshes_on_65_mm_ascent_independently_of_jaw(self):
        route = LiftRecoveryRouting(calibrated_handoff=True)
        route.start(0, 0.054)
        self.assertFalse(route.refresh_on_ascent(0.055, 0.20))
        self.assertFalse(route.refresh_on_ascent(0.064, 0.415))
        self.assertTrue(route.refresh_on_ascent(0.065, 0.415))
        self.assertFalse(route.refresh_on_ascent(0.066, 0.415))
        self.assertFalse(route.refresh_on_ascent(0.064, 0.43))
        self.assertTrue(route.refresh_on_ascent(0.065, 0.43))
        self.assertEqual(route.height_refreshes, 2)

    def test_first_physics_lift_tick_requires_three_consecutive_supported_frames(self):
        rollout = self._rollout()
        rollout.first_lift_only = False
        sim = rollout.sim = SimpleNamespace(
            model=SimpleNamespace(geom=lambda _: SimpleNamespace(id=0)),
            cubes=[10],
            cube_positions=np.array([[0.0, 0.0, 0.060]]),
        )
        score = rollout.lift_score = _LiftScore(sim)
        score.pad_support = Mock(side_effect=[np.array([bits]) for bits in (3, 1, 3, 3, 3, 0)])
        for step in range(1, 7):
            rollout.steps = step
            self.assertFalse(rollout._step_success(False))
            self.assertEqual(rollout.first_physics_lift_step, 5 if step >= 5 else None)

    def test_lift_observer_retains_only_encoder_and_reuses_live_b1_packing(self):
        camera = "observation.images.overhead"
        config = SimpleNamespace(
            image_features={camera: (3, 2, 4)}, robot_state_feature=(6,), use_pose_memory=False
        )
        encoder = Mock(return_value=torch.from_numpy(_poses(held=True)[None]))
        loaded = []

        class ObserverPolicy:
            pass

        def load(_checkpoint, _device):
            policy = ObserverPolicy()
            policy.config = config
            policy.pose_encoder = encoder
            policy.pose_camera_keys = (camera,)
            loaded.append(ref(policy))

            def preprocess(batch):
                batch["observation.state"] = batch["observation.state"] + 0.5
                return batch

            return policy, preprocess, None

        with patch("so101_diamond.macro_rollout._load_act", side_effect=load):
            observer = _load_lift_observer("observer", "cpu", SimpleNamespace(config=config))
        self.assertIsNone(loaded[0]())
        encoder.eval.assert_called_once()
        rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        joints = np.arange(6, dtype=np.float32)
        result = observer([{camera: rgb, "observation.state": joints}])
        np.testing.assert_array_equal(result, _poses(held=True))
        pictures, state = encoder.call_args.args
        expected_rgb = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0)
        torch.testing.assert_close(pictures[0], expected_rgb, check_stride=True)
        torch.testing.assert_close(state, torch.from_numpy(joints[None] + 0.5))

    @staticmethod
    def _rollout():
        rollout = _MacroRollout.__new__(_MacroRollout)
        rollout.placement_routing = PlacementRouting()
        rollout.turn_routing = None
        rollout.lift_recovery_routing = None
        rollout.late_assembly_routing = None
        rollout.assembly_recovery_routing = None
        rollout.staged_cadence_step = None
        rollout.staged_yaw_tolerance_deg = None
        rollout.steps = 0
        rollout._read_pinch = Mock(return_value=PINCH)
        return rollout

    @staticmethod
    def _primary(poses, *, joint_target_head=False):
        actor = SimpleNamespace(
            config=SimpleNamespace(
                use_learned_query_boundaries=True,
                use_joint_target_head=joint_target_head,
            ),
            poses=poses,
            phase=TaskPhase.PLACE,
        )

        def predict(_batch, *, with_joint_fallback=False):
            scores = torch.zeros(1, len(TaskPhase))
            scores[0, actor.phase] = 1
            width = MOTION_OUTPUT_SIZE + (JOINT_TARGET_SIZE if with_joint_fallback else 0)
            return torch.ones(1, 1, width), torch.from_numpy(actor.poses[None]), scores

        actor.predict_motion_chunk_with_routing = Mock(side_effect=predict)
        actor.predict_motion_chunk_with_poses = Mock(side_effect=lambda batch: predict(batch)[:2])
        return actor, lambda batch: batch

    @staticmethod
    def _specialist(value, *, count=3):
        actor = SimpleNamespace(
            config=SimpleNamespace(use_learned_query_boundaries=False),
            predict_motion_chunk=Mock(
                return_value=torch.full((1, count, MOTION_OUTPUT_SIZE), value)
            ),
        )
        return actor, lambda batch: batch
