#!/usr/bin/env bash
set -euo pipefail

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work=$(realpath "${1:?work directory required}")
checkpoint=$(realpath "${2:?rgb2 pretrained checkpoint required}")
export PYTHONPATH="$checkout/src" MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="$MUJOCO_GL"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 LEROBOT_VIDEO_DECODER_CACHE_SIZE=48
if [[ $MUJOCO_GL == egl && -r /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi
cd "$checkout"
reference=reports/camera-rig-act
roster=reports/first-grasp-dagger/test-roster.json
mkdir -p "$work/results" "$work/models"

if [[ ! -s "$work/results/collection.json" ]]; then
    python experiments/first_grasp.py collect "$checkpoint" "$work/results" \
        >"$work/results/collect.log" 2>&1
fi
if [[ ! -s "$work/data/pairs.json" ]]; then
    python experiments/first_grasp.py record "$reference/source-actions.npz" \
        "$reference/generation.json" "$work/results" "$work/data" \
        >"$work/results/record.log" 2>&1
fi
for variant in control dagger; do
    if [[ ! -s "$work/models/$variant/training.json" ]]; then
        python experiments/train_first_grasp.py "$variant" "$checkpoint" "$work/data" \
            "$work/models/$variant" >"$work/results/train-$variant.log" 2>&1
    fi
done

for variant in rgb2 control dagger; do
    model="$work/models/$variant"
    if [[ $variant == rgb2 ]]; then model=$checkpoint; fi
    if [[ ! -s "$work/results/lift-$variant.json" ]]; then
        python experiments/first_grasp.py evaluate "$model" "$roster" \
            "$work/results/lift-$variant.json" >"$work/results/eval-lift-$variant.log" 2>&1
    fi
done
python experiments/first_grasp.py compare "$work/results/lift-control.json" \
    "$work/results/lift-dagger.json" "$work/results/lift-comparison.json"

if python -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["difference"] <= 0)' \
    "$work/results/lift-comparison.json"; then
    for variant in control dagger; do
        if [[ ! -s "$work/results/full-$variant.json" ]]; then
            python experiments/first_grasp.py evaluate "$work/models/$variant" "$roster" \
                "$work/results/full-$variant.json" --full >"$work/results/eval-full-$variant.log" 2>&1
        fi
    done
    python experiments/first_grasp.py compare "$work/results/full-control.json" \
        "$work/results/full-dagger.json" "$work/results/full-comparison.json"
fi
cp "$work/data/pairs.json" "$roster" "$work/results/"
(
    cd "$work"
    sha256sum models/*/* results/* > artifacts.sha256
    tar -cf export.tar.tmp models results artifacts.sha256
    mv export.tar.tmp export.tar
    sha256sum export.tar > export.sha256
)
