from unittest import TestCase

import numpy as np

from scripts.init_phase_motion_heads import _expand_phase_rows


class Rows(np.ndarray):
    def new_zeros(self, shape):
        return np.zeros(shape, dtype=self.dtype)


class PhaseWarmStartTest(TestCase):
    def test_repeats_command_and_anchor_rows_before_gates_and_unchanged_turn_outputs(self):
        roles = 5
        for command_rows, suffix_rows in ((35, 0), (47, 7), (51, 10)):
            with self.subTest(command_rows=command_rows, suffix_rows=suffix_rows):
                rows = command_rows + suffix_rows
                weight = np.arange(rows * 4, dtype=np.float32).reshape(rows, 4).view(Rows)
                bias = np.arange(rows, dtype=np.float32).view(Rows)
                values = np.array([2, -3, 5, -8], dtype=np.float32)
                original = weight @ values + bias

                expanded_weight = _expand_phase_rows(weight, command_rows, roles, np.concatenate)
                expanded_bias = _expand_phase_rows(bias, command_rows, roles, np.concatenate)
                expanded = expanded_weight @ values + expanded_bias

                # split_turn_outputs first removes the suffix.
                role_end = roles * (command_rows + 1)
                np.testing.assert_array_equal(expanded[role_end:], original[command_rows:])

                # _select_phase_motion unflattens the commands and selects an entire row block.
                commands = expanded[: role_end - roles].reshape(roles, command_rows)
                logits = expanded[role_end - roles : role_end]
                np.testing.assert_array_equal(logits, 0)
                np.testing.assert_array_equal(
                    commands, np.broadcast_to(original[:command_rows], commands.shape)
                )
                np.testing.assert_array_equal(commands[logits.argmax()], original[:command_rows])
