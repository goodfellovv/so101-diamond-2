"""Use LeRobot's standard ACT observation and action processors."""

from lerobot.policies.act.processor_act import (
    make_act_pre_post_processors as make_diamond_act_pre_post_processors,
)

__all__ = ["make_diamond_act_pre_post_processors"]
