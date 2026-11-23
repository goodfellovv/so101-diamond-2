"""Episode-local context for motions already issued by the policy."""

import numpy as np

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .motion import CartesianLine, JointMove, Motion, PoseMove

MOTION_OUTPUT_SIZE = 20
JOINT_TARGET_SIZE = 5
QUERY_BOUNDARY_INDEX = 3
GRASP_FRAME_INDEX = 4
MOTION_ROLE_INDEX = 5
PLACEMENT_YAW_GATE_INDEX = 6
PLACEMENT_YAW_RESIDUAL_INDEX = 7
MOTION_HISTORY = "observation.motion_history"
DESIRED_STAGING_SLOT = "observation.desired_staging_slot"
HISTORY_COUNT = 2
HISTORY_WIDTH = MOTION_OUTPUT_SIZE + 1


class MotionHistory:
    def __init__(self) -> None:
        self.records = np.zeros((HISTORY_COUNT, HISTORY_WIDTH), dtype=np.float32)

    def observe(self) -> np.ndarray:
        return self.records.copy()

    def append(self, motion: Motion) -> None:
        row = np.zeros(HISTORY_WIDTH, dtype=np.float32)
        if isinstance(motion, JointMove):
            row[0] = 1
            row[2:8] = motion.target
            row[17] = np.log1p(motion.steps)
        else:
            row[8:11] = (motion.position - POSITION_ORIGIN_M) / POSITION_SCALE_M
            row[11:17] = motion.frame[:, :2].T.reshape(-1)
            if isinstance(motion, PoseMove):
                row[0] = 1
                row[2] = motion.gripper
                row[17] = np.log1p(motion.steps)
            elif isinstance(motion, CartesianLine):
                row[1] = 1
                row[19] = np.log(motion.speed)
        row[18] = np.log1p(motion.settle)
        row[-1] = 1
        self.records[:-1] = self.records[1:]
        self.records[-1] = row
