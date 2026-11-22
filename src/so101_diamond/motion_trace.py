"""Record actuator motions at the demonstration controller's movement boundaries."""

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .expert import Expert
from .motion import CartesianLine, JointMove, Motion, MotionController, line_steps
from .sim import FPS, DiamondSim


@dataclass(frozen=True)
class MotionSpan:
    """A motion and its half-open interval in the emitted action log."""

    start: int
    stop: int
    motion: Motion
    steps: int


class MotionTracing:
    """Instrument an original teacher without changing its actuator commands."""

    def __init__(self, sim: DiamondSim) -> None:
        super().__init__(sim)
        self.spans: list[MotionSpan] = []
        self._inside_movement = False

    @contextmanager
    def _capture(self):
        self._inside_movement = True
        try:
            yield len(self.action_log)
        finally:
            self._inside_movement = False

    def _step(self, action: np.ndarray) -> None:
        start = len(self.action_log)
        super()._step(action)
        if not self._inside_movement:
            self.spans.append(MotionSpan(start, start + 1, JointMove(action.copy(), 0, 1), 0))

    def _move(self, target: np.ndarray, settle: int = 2, *, steps: int | None = None) -> None:
        with self._capture() as start:
            if steps is None:
                super()._move(target, settle)
            else:
                super()._move(target, settle, steps=steps)
        stop = len(self.action_log)
        if start < stop:
            length = stop - start - settle
            motion = JointMove(target.copy(), length, settle)
            self.spans.append(MotionSpan(start, stop, motion, length))

    def _line(
        self, position: np.ndarray, orientation: Rotation, settle: int = 2, speed: float = 0.15
    ) -> None:
        steps = line_steps(self.sim.data.site_xpos[self.site], position, FPS, speed)
        with self._capture() as start:
            try:
                super()._line(position, orientation, settle, speed)
            finally:
                stop = len(self.action_log)
                if start < stop:
                    motion = CartesianLine(position.copy(), orientation.as_matrix(), speed, settle)
                    self.spans.append(MotionSpan(start, stop, motion, steps))


class TracedExpert(MotionTracing, Expert):
    """Instrument the full assembly teacher."""


def replay_traced_motions(controller: MotionController, spans: Iterable[MotionSpan]) -> None:
    stop = 0
    for span in spans:
        if span.start != stop or span.stop <= span.start:
            raise ValueError("Motion spans must be contiguous and nonempty")
        controller.execute(span.motion, limit=span.stop - span.start)
        stop = span.stop
