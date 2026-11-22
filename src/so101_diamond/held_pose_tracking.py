"""Use measured pinch motion to associate a current RGB held-cube hypothesis."""

from dataclasses import dataclass

import numpy as np

HELD_HEIGHT_M = 0.030
HELD_RADIUS_M = 0.026
RELEASE_JAW_RAD = 0.28


def held_mask(centers: np.ndarray, pinch: np.ndarray) -> np.ndarray:
    return (centers[:, 2] >= HELD_HEIGHT_M) & (
        np.linalg.norm(centers - pinch, axis=1) <= HELD_RADIUS_M
    )


def held_peak(centers: np.ndarray, pinch: np.ndarray) -> int | None:
    valid = held_mask(centers, pinch)
    if not valid.any():
        return None
    return int(np.where(valid, np.linalg.norm(centers - pinch, axis=1), np.inf).argmin())


@dataclass(frozen=True)
class HeldPoseChoice:
    native: int | None
    hand: int | None
    track_available: bool


class HeldCenterTrack:
    """Track one confirmed local center; alternatives remain current RGB detections."""

    def __init__(
        self,
        *,
        max_age: int = 40,
        seed_radius: float = 0.012,
        innovation: float = 0.010,
        minimum_logit: float = 0.0,
    ) -> None:
        self.max_age = max_age
        self.seed_radius = seed_radius
        self.innovation = innovation
        self.minimum_logit = minimum_logit
        self.reset()

    def reset(self) -> None:
        self._relative: np.ndarray | None = None
        self._last_observed: int | None = None

    def update(
        self,
        peaks: np.ndarray,
        hand: np.ndarray,
        logits: np.ndarray,
        pinch: np.ndarray,
        frame: np.ndarray,
        *,
        tick: int,
        jaw: float,
        jaw_opened: bool = False,
    ) -> HeldPoseChoice:
        native = held_peak(peaks, pinch)
        if (
            not np.isfinite(jaw)
            or jaw >= RELEASE_JAW_RAD
            or not np.isfinite(pinch).all()
            or not np.isfinite(frame).all()
        ):
            self.reset()
            return HeldPoseChoice(native, None, False)
        if jaw_opened or (
            self._last_observed is not None and not 0 <= tick - self._last_observed <= self.max_age
        ):
            self.reset()

        tracked = None if self._relative is None else pinch + frame @ self._relative
        if native is not None:
            reliable = (
                held_mask(peaks, pinch).sum() == 1
                and np.linalg.norm(peaks[native] - pinch) <= self.seed_radius
            )
            if tracked is not None and np.linalg.norm(peaks[native] - tracked) > self.innovation:
                self.reset()
                return HeldPoseChoice(native, None, False)
            if reliable:
                self._relative = frame.T @ (peaks[native] - pinch)
                self._last_observed = tick
            return HeldPoseChoice(native, None, self._relative is not None)
        if tracked is None:
            return HeldPoseChoice(None, None, False)

        distance = np.linalg.norm(hand - tracked, axis=1)
        valid = (
            held_mask(hand, pinch)
            & (distance <= self.innovation)
            & np.isfinite(logits)
            & (logits >= self.minimum_logit)
        )
        if not valid.any():
            return HeldPoseChoice(None, None, True)
        # A positional prior can break a visual ambiguity without replacing visual scores.
        score = logits - 0.5 * (distance / (self.innovation / 2)) ** 2
        chosen = int(np.where(valid, score, -np.inf).argmax())
        return HeldPoseChoice(None, chosen, True)
