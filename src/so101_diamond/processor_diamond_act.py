"""Carry cube labels through the standard ACT training pipeline."""

from lerobot.lerobot_types import TransitionKey
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.processor import load_pretrained_policy_processors
from lerobot.processor.converters import batch_to_transition

from .cube_labels import CUBE_POSE

RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


def _rgb_stats(config, dataset_stats):
    stats = dict(dataset_stats or {})
    for image in config.image_features:
        stats[image] = {"mean": RGB_MEAN, "std": RGB_STD}
    return stats


def _batch_with_cube_labels(batch):
    transition = batch_to_transition(batch)
    if CUBE_POSE in batch:
        transition[TransitionKey.COMPLEMENTARY_DATA][CUBE_POSE] = batch[CUBE_POSE]
    return transition


def make_diamond_act_pre_post_processors(config, dataset_stats=None):
    if config.imagenet_rgb:
        dataset_stats = _rgb_stats(config, dataset_stats)
    preprocessor, postprocessor = make_act_pre_post_processors(config, dataset_stats)
    preprocessor.to_transition = _batch_with_cube_labels
    return preprocessor, postprocessor


def make_diamond_act_pre_post_processors_from_pretrained(
    *,
    config,
    pretrained_path,
    revision,
    preprocessor_overrides,
    postprocessor_overrides,
    preprocessor_config_filename,
    postprocessor_config_filename,
    **_,
):
    # Resuming or evaluating keeps saved statistics unless a caller supplies new ones.
    normalizer = (preprocessor_overrides or {}).get("normalizer_processor", {})
    if config.imagenet_rgb and normalizer.get("stats") is not None:
        preprocessor_overrides = {
            **preprocessor_overrides,
            "normalizer_processor": {
                **normalizer,
                "stats": _rgb_stats(config, normalizer["stats"]),
            },
        }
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
