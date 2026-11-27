import numpy as np

from so101_diamond.joint_history import JOINT_COUNT, LAGS, JointHistory, recorded_histories


def test_recorded_history_matches_live_history_across_resets():
    neutral = np.full(2 * JOINT_COUNT, -1, dtype=np.float32)
    lengths = (max(LAGS) + 4, max(LAGS) + 7)
    pairs = np.arange(sum(lengths) * len(neutral), dtype=np.float32).reshape(-1, len(neutral))
    frame_index = np.concatenate([np.arange(length) for length in lengths])
    recorded = recorded_histories(pairs, frame_index, neutral)
    live = JointHistory(neutral)
    for index, frame in enumerate(frame_index):
        if frame == 0:
            live.clear()
        expected = np.concatenate([pairs[index - lag] if frame >= lag else neutral for lag in LAGS])
        np.testing.assert_array_equal(recorded[index], expected)
        np.testing.assert_array_equal(live.observation(), expected)
        live.append(pairs[index, :JOINT_COUNT], pairs[index, JOINT_COUNT:])
