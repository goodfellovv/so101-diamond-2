#!/usr/bin/env bash
set -euo pipefail

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work=$(realpath "${1:?work directory required}")
checkpoint=$(realpath "${2:?rgb2 checkpoint required}")
dataset=$(realpath "${3:?first-grasp paired dataset required}")
export PYTHONPATH="$checkout/src" MUJOCO_GL="${MUJOCO_GL:-egl}" PYTHONUNBUFFERED=1
export PYOPENGL_PLATFORM="$MUJOCO_GL"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 LEROBOT_VIDEO_DECODER_CACHE_SIZE=48
if [[ $MUJOCO_GL == egl && -r /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi
cd "$checkout"
mkdir -p "$work/models" "$work/results"
roster=reports/act-joint-history/test-roster.json

for variant in control history; do
    if [[ ! -s "$work/models/$variant/training.json" ]]; then
        python experiments/act_history.py train "$variant" "$checkpoint" "$dataset" \
            "$work/models/$variant" >"$work/results/train-$variant.log" 2>&1
    fi
done
for variant in control history; do
    if [[ ! -s "$work/results/lift-$variant.json" ]]; then
        python experiments/act_history.py evaluate "$work/models/$variant" "$roster" \
            "$work/results/lift-$variant.json" >"$work/results/eval-lift-$variant.log" 2>&1
    fi
done
python experiments/act_history.py compare "$work/results/lift-control.json" \
    "$work/results/lift-history.json" "$work/results/lift-comparison.json"

if python -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["difference"] <= 0)' \
    "$work/results/lift-comparison.json"; then
    for variant in control history; do
        if [[ ! -s "$work/results/full-$variant.json" ]]; then
            python experiments/act_history.py evaluate "$work/models/$variant" "$roster" \
                "$work/results/full-$variant.json" --full >"$work/results/eval-full-$variant.log" 2>&1
        fi
    done
    python experiments/act_history.py compare "$work/results/full-control.json" \
        "$work/results/full-history.json" "$work/results/full-comparison.json"
fi
cp "$roster" reports/act-joint-history/protocol.md "$work/results/"
sha256sum experiments/{act_history.py,run_act_history.sh,train_first_grasp.py} \
    src/so101_diamond/joint_history.py "$roster" > "$work/results/source-files.sha256"
(
    cd "$work"
    sha256sum models/*/* results/* > artifacts.sha256
    tar -cf export.tar.partial models results artifacts.sha256
    mv export.tar.partial export.tar
    sha256sum export.tar > export.sha256.partial
    mv export.sha256.partial export.sha256
)
