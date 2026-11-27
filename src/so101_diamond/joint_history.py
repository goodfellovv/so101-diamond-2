"""Past joint measurements and issued commands at fixed offsets from each observation."""

from collections import deque

import numpy as np

from .scene import JOINTS

# Five preceding ACT queries at the scene's 20 Hz control rate.
LAGS = (4, 8, 12, 16, 20)
JOINT_COUNT = len(JOINTS)
HISTORY_WIDTH = 2 * JOINT_COUNT * len(LAGS)


def recorded_histories(
    pairs: np.ndarray, frame_index: np.ndarray, neutral: np.ndarray
) -> np.ndarray:
    """Build causal histories from ordered episode rows of (measured joints, command)."""
    lags = np.asarray(LAGS)
    valid = frame_index[:, None] >= lags
    previous = np.arange(len(pairs))[:, None] - lags
    history = np.where(valid[:, :, None], pairs[np.maximum(previous, 0)], neutral)
    return history.reshape(len(pairs), HISTORY_WIDTH)


class JointHistory:
    def __init__(self, neutral: np.ndarray) -> None:
        self.neutral = neutral
        self.pairs: deque[np.ndarray] = deque(maxlen=max(LAGS))

    def clear(self) -> None:
        self.pairs.clear()

    def append(self, state: np.ndarray, command: np.ndarray) -> None:
        self.pairs.append(np.concatenate((state, command)).astype(np.float32))

    def observation(self) -> np.ndarray:
        return np.concatenate(
            [self.pairs[-lag] if len(self.pairs) >= lag else self.neutral for lag in LAGS]
        )
