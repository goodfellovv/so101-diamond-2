"""Carry cube labels through the standard ACT training pipeline."""

from lerobot.lerobot_types import TransitionKey
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.processor import load_pretrained_policy_processors
from lerobot.processor.converters import batch_to_transition

from .cube_labels import CUBE_POSE


def _batch_with_cube_labels(batch):
    transition = batch_to_transition(batch)
    if CUBE_POSE in batch:
        transition[TransitionKey.COMPLEMENTARY_DATA][CUBE_POSE] = batch[CUBE_POSE]
    return transition


def make_diamond_act_pre_post_processors(config, dataset_stats=None):
    preprocessor, postprocessor = make_act_pre_post_processors(config, dataset_stats)
    preprocessor.to_transition = _batch_with_cube_labels
    return preprocessor, postprocessor


def make_diamond_act_pre_post_processors_from_pretrained(
    *,
    pretrained_path,
    revision,
    preprocessor_overrides,
    postprocessor_overrides,
    preprocessor_config_filename,
    postprocessor_config_filename,
    **_,
):
    preprocessor, postprocessor = load_pretrained_policy_processors(
        pretrained_path,
        revision=revision,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
        preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
    )
    preprocessor.to_transition = _batch_with_cube_labels
    return preprocessor, postprocessor
