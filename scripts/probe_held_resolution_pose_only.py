"""Use larger RGB only for dense pose estimation in a held-fixture replay."""
from functools import partial

from lerobot.utils.constants import OBS_IMAGES
from torch.nn.functional import interpolate

import native_held_release

native_load = native_held_release._load_act
native_held_release.DiamondSim = partial(native_held_release.DiamondSim, image_size=192)


def resize_actor_images(module, args):
    (batch,) = args
    images = [
        interpolate(image, size=(144, 144), mode="bilinear", align_corners=False, antialias=True)
        for image in batch[OBS_IMAGES]
    ]
    return ({**batch, OBS_IMAGES: images},)


def load_policy(checkpoint, device):
    policy, preprocess, postprocess = native_load(checkpoint, device)
    policy.model.register_forward_pre_hook(resize_actor_images)
    return policy, preprocess, postprocess


native_held_release._load_act = load_policy
native_held_release.main()
