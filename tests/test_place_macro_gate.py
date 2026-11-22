from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from so101_diamond.macro_rollout import _PlaceMacroGate, _predict_assembly_handoff, _predict_handoff
from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_OUTPUT_SIZE
from so101_diamond.waypoint_labels import TaskPhase


def _phase(phase=TaskPhase.PLACE, score=8):
    logits = np.zeros((1, len(TaskPhase)))
    logits[0, phase] = score
    return logits


def _commands(count, x):
    values = np.zeros((1, count, MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE))
    values[..., 0] = 1.0
    values[..., 2] = 0.19
    values[..., 8] = x
    values[..., 11] = 1.0
    values[..., 15] = 1.0
    return values


class PlaceMacroGateTest(TestCase):
    def setUp(self):
        self.primary = (
            SimpleNamespace(config=SimpleNamespace(use_learned_query_boundaries=True)),
            None,
        )
        self.candidate = object(), None
        self.staged = (
            SimpleNamespace(config=SimpleNamespace(use_learned_query_boundaries=False)),
            None,
        )
        self.q = _commands(6, 0.0)
        self.c = _commands(1, 0.1)
        self.s = _commands(3, 0.2)
        self.poses = np.zeros((1, 4, 9))
        self.observations = [{"observation.state": np.array([0, 0, 0, 0, 0, 0.20])}]

    @staticmethod
    def _rollout(*, compressing=False, last_jaw=0.19):
        return SimpleNamespace(
            _read_pinch=lambda: np.zeros(3),
            limit=2400,
            steps=100,
            sim=SimpleNamespace(limits=np.tile([-1.0, 1.0], (6, 1))),
            staged_cadence_step=None,
            use_staged_cadence=Mock(return_value=compressing),
            last_command=np.array([0, 0, 0, 0, 0, last_jaw]),
            gated_place_macros=0,
        )

    def _predict(self, rollout, mode, *, q_phase=None, c_phase=None):
        q_phase = _phase() if q_phase is None else q_phase
        c_phase = _phase() if c_phase is None else c_phase

        def outputs(policy, preprocess, observations, count, *, with_poses=False, with_phase=False):
            self.assertIs(observations, self.observations)
            if policy is self.primary[0]:
                self.assertEqual(count, 6)
                return self.q, self.poses, q_phase
            if policy is self.candidate[0]:
                self.assertEqual(count, 1)
                self.assertTrue(with_phase)
                return self.c, self.poses, c_phase
            self.assertIs(policy, self.staged[0])
            self.assertEqual(count, 3)
            return self.s, self.poses, None

        stage_options = {"staged": self.staged, "staged_motions_per_query": 3}
        with patch(
            "so101_diamond.macro_rollout._predict_macro_outputs", side_effect=outputs
        ) as predict:
            if mode == "stock":
                chunk = _predict_handoff(
                    rollout, self.observations, self.primary, self.staged, 6, 3
                )
            else:
                chunk = _predict_assembly_handoff(
                    rollout,
                    self.observations,
                    self.primary,
                    None,
                    6,
                    3,
                    place_gate=_PlaceMacroGate(self.candidate, mode, 0.90),
                    **stage_options,
                )
            return chunk, predict.call_count

    def test_candidate_and_paired_q_both_return_one_native_macro(self):
        for mode, expected in (("candidate", self.c), ("gated-q", self.q[:, :1])):
            with self.subTest(mode=mode):
                rollout = self._rollout()
                chunk, calls = self._predict(rollout, mode)
                np.testing.assert_array_equal(chunk, expected)
                self.assertEqual(calls, 2)
                self.assertEqual(rollout.gated_place_macros, 1)
                self.assertTrue(rollout.learned_query_boundaries)
                np.testing.assert_array_equal(rollout.staged_grasp_poses, self.poses[0])

    def test_unadmitted_queries_use_all_original_q_commands(self):
        stock, _ = self._predict(self._rollout(), "stock")
        cases = (
            ("turn", _phase(TaskPhase.TURN), _phase(), 0.20, 0.19, 0.19, False),
            ("low q confidence", _phase(score=2), _phase(), 0.20, 0.19, 0.19, False),
            ("candidate disagrees", _phase(), _phase(TaskPhase.PICK), 0.20, 0.19, 0.19, False),
            ("open measured jaw", _phase(), _phase(), 0.30, 0.19, 0.19, False),
            ("Q opens", _phase(), _phase(), 0.20, 0.33, 0.19, False),
            ("candidate opens", _phase(), _phase(), 0.20, 0.19, 0.21, False),
            ("changes kind", _phase(), _phase(), 0.20, 0.19, 0.19, True),
        )
        for case, q_phase, c_phase, measured, q_jaw, c_jaw, line in cases:
            with self.subTest(case=case):
                self.observations[0]["observation.state"][-1] = measured
                self.q[..., 2] = q_jaw
                self.c[..., 2] = c_jaw
                self.c[..., :2] = [0.0, 1.0] if line else [1.0, 0.0]
                for mode in ("candidate", "gated-q"):
                    rollout = self._rollout()
                    actual, _ = self._predict(rollout, mode, q_phase=q_phase, c_phase=c_phase)
                    np.testing.assert_array_equal(actual, stock)
                    self.assertEqual(rollout.gated_place_macros, 0)

    def test_compression_keeps_its_existing_priority(self):
        rollout = self._rollout(compressing=True)
        commands, calls = self._predict(rollout, "candidate")
        np.testing.assert_array_equal(commands, self.s)
        self.assertEqual(calls, 2)  # Q and compression only.
        self.assertEqual(rollout.gated_place_macros, 0)

    def test_cartesian_admission_rejects_pending_opening_or_invalid_frame(self):
        self.q[..., :2] = [0.0, 1.0]
        self.c[..., :2] = [0.0, 1.0]
        for jaw, admitted in ((0.19, True), (0.33, False)):
            with self.subTest(last_command_jaw=jaw):
                rollout = self._rollout(last_jaw=jaw)
                commands, _ = self._predict(rollout, "candidate")
                np.testing.assert_array_equal(commands, self.c if admitted else self.q)
                self.assertEqual(rollout.gated_place_macros, int(admitted))
        self.c[..., 11:17] = 0.0
        rollout = self._rollout()
        commands, _ = self._predict(rollout, "candidate")
        np.testing.assert_array_equal(commands, self.q)
        self.assertEqual(rollout.gated_place_macros, 0)
