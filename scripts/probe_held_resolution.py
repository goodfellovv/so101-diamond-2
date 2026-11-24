"""Replay the same held fixtures with a different RGB render size."""
import sys
from functools import partial

import native_held_release

resolution = int(sys.argv.pop(1))
native_held_release.DiamondSim = partial(native_held_release.DiamondSim, image_size=resolution)
native_held_release.main()
