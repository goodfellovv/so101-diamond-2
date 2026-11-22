from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch

from so101_diamond.cube_labels import encode_cube_poses
from so101_diamond.macro_rollout import (
    STAGING_CENTERS,
    _MacroRollout,
    _PlacementTimeout,
    _predict_assembly_handoff,
    _predict_placement_handoff,
)
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import (
    PLACEMENT_RETRY_DELAY,
    PLACEMENT_TICK_LIMIT,
    SPECIALIST_RETRY_DELAY,
    TURN_TICK_LIMIT,
    PlacementRouting,
    TurnRouting,
)
from so101_diamond.scene import CUBE_COUNT, HALF_CUBE, TURN_XY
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

    @staticmethod
    def _rollout():
        rollout = _MacroRollout.__new__(_MacroRollout)
        rollout.placement_routing = PlacementRouting()
        rollout.turn_routing = None
        rollout.staged_cadence_step = None
        rollout.staged_yaw_tolerance_deg = None
        rollout.steps = 0
        rollout._read_pinch = Mock(return_value=PINCH)
        return rollout

    @staticmethod
    def _primary(poses):
        actor = SimpleNamespace(
            config=SimpleNamespace(use_learned_query_boundaries=True),
            poses=poses,
            phase=TaskPhase.PLACE,
        )

        def predict(_batch):
            scores = torch.zeros(1, len(TaskPhase))
            scores[0, actor.phase] = 1
            return torch.ones(1, 1, MOTION_OUTPUT_SIZE), torch.from_numpy(actor.poses[None]), scores

        actor.predict_motion_chunk_with_routing = Mock(side_effect=predict)
        return actor, lambda batch: batch

    @staticmethod
    def _specialist(value):
        actor = SimpleNamespace(
            config=SimpleNamespace(use_learned_query_boundaries=False),
            predict_motion_chunk=Mock(return_value=torch.full((1, 3, MOTION_OUTPUT_SIZE), value)),
        )
        return actor, lambda batch: batch
