#!/usr/bin/env bash
set -euo pipefail

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
workspace=$(realpath "${1:?Runpod experiment working directory required}")
input="$workspace/input"
data="$workspace/data"
run="$workspace/runs/discrete-active-target"
bundle="$input/baseline"
warm="$input/mid-stage-18k"
experiment="$checkout/tools/runpod/experiment.sh"
mkdir -p "$run"
if [[ ! -r "$data/dataset/meta/info.json" || ! -s "$data/labels/motions.npz" ]]; then
    bash "$checkout/tools/runpod/prepare-pod.sh" "$workspace" 2>&1 | tee "$run/setup.log"
fi

export SO101_PYTHON="$workspace/venv/bin/python"
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCH_HOME="$input/torch-cache"
bash "$experiment" train "$bundle" "$data/dataset" "$data/labels" "$warm" "$run"

candidate="$run/policy/checkpoints/last/pretrained_model"
shopt -s nullglob
fixtures=("$data"/fixtures/native/holdout-*)
(( ${#fixtures[@]} > 0 )) || { echo 'Native held-out fixtures are missing' >&2; exit 1; }
bash "$experiment" snapshots "$bundle" "$warm" "$candidate" "$run" "${fixtures[@]}"
bash "$experiment" pilot "$bundle" "$candidate" "$run" 33000 34000 12
