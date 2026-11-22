#!/usr/bin/env bash
set -euo pipefail

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
workspace=$(realpath "${1:?working directory containing input and runs required}")
input="$workspace/input"
venv="$workspace/venv"
mkdir -p "$workspace/runs"

[[ -r /tmp/so101-guard/armed ]] || { echo 'The Pod stop timer is not ready' >&2; exit 1; }
read -r stop_at stop_pid </tmp/so101-guard/armed
kill -0 "$stop_pid"
(( $(date +%s) < stop_at ))
if ! ldconfig -p | grep -q 'libEGL.so.1' || ! command -v ffmpeg >/dev/null; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get -qq update
    apt-get -yq install --no-install-recommends libegl1 libgl1 libglvnd0 ffmpeg
fi

bash "$checkout/tools/runpod/image.sh" install "$input/wheelhouse" "$venv"
export PATH="$venv/bin:$PATH" PYTHONPATH="$checkout/src" PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -r /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi

python - <<'PY'
import json
import os
from importlib.metadata import version
from time import perf_counter

import torch
import torchvision
from OpenGL.GL import GL_VENDOR, glGetString

from so101_diamond.sim import DiamondSim

assert torch.__version__.startswith('2.8.0') and torchvision.__version__.startswith('0.23.0')
assert torch.version.cuda == '12.8' and torch.cuda.device_count() == 1
assert version('mujoco') == '3.17.0' and version('lerobot') == '0.7.0'
torch.zeros((256, 256), device='cuda').sum().item()
with DiamondSim() as sim:
    sim.reset(1, 'blue_side')
    sim.observe()
    vendor = glGetString(GL_VENDOR).decode()
    assert 'NVIDIA' in vendor, vendor
    start = perf_counter()
    for _ in range(48):
        sim.observe()
    rate = 48 / (perf_counter() - start)
print(json.dumps({'gpu': torch.cuda.get_device_name(0), 'cpus': len(os.sched_getaffinity(0)),
                  'gl_vendor': vendor, 'rgb_pairs_per_sec': rate}, indent=2))
PY

(cd "$input" && sha256sum --check --quiet mid-stage-training.tar.sha256 native-midpoint-corrections.tar.sha256)
python "$checkout/tools/runpod/prepare_data.py" "$input/mid-stage-training.tar" \
    "$input/native-midpoint-corrections.tar" "$workspace/data"
