#!/usr/bin/env bash
set -euo pipefail

work=$(realpath "${1:?work directory with input/source-actions.npz and input/warm-act required}")
checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
steps=${2:-12000}
per_domain=${3:-32}
phase=${4:-paired}
export PYTHONPATH="$checkout/src" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 LEROBOT_VIDEO_DECODER_CACHE_SIZE=48
if [[ -r /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi

mkdir -p "$work/results"
cd "$checkout"
roster="$work/results/test-roster.json"
dataset="$work/data"

train_variant() {
    local variant=$1 initializer=$2
    lerobot-train --config_path=configs/act.json --dataset.root="$dataset/$variant" \
        --dataset.repo_id="local/so101-rig-$variant" --dataset.video_backend=torchcodec \
        --dataset.image_transforms.enable=false --policy.path="$initializer" \
        --policy.device=cuda --policy.input_features=null --policy.pretrained_backbone_weights=null \
        --policy.push_to_hub=false --accelerator.mixed_precision=bf16 \
        --batch_size=16 --num_workers=5 --steps="$steps" --save_freq="$(( steps / 2 ))" \
        --log_freq=100 --seed=2026 --output_dir="$work/$variant" \
        >"$work/results/train-$variant.log" 2>&1
}

if [[ $phase == oracle ]]; then
    initializer="$work/input/oracle-act"
    python experiments/camera_rig.py oracle-dataset "$dataset/rgb3" "$work/input/warm-act" \
        "$dataset/oracle" "$initializer" >"$work/results/oracle-dataset.log" 2>&1
    train_variant oracle "$initializer"
    python experiments/camera_rig.py evaluate "$work/oracle/checkpoints/last/pretrained_model" \
        "$roster" "$work/results/oracle" --scope held --oracle \
        >"$work/results/eval-oracle.log" 2>&1
    python experiments/camera_rig.py compare "$work/results"
    exit
fi

if [[ $phase == paired ]]; then
    python experiments/camera_rig.py roster "$roster" --per-domain "$per_domain" --workers 3 \
        >"$work/results/roster.log" 2>&1 &
    roster_pid=$!
    trap 'kill "$roster_pid" 2>/dev/null || true' EXIT
    python experiments/camera_rig.py dataset "$work/input/source-actions.npz" "$dataset" --workers 6 \
        >"$work/results/dataset.log" 2>&1
    wait "$roster_pid"
    trap - EXIT
elif [[ $phase != train ]]; then
    echo 'Expected paired, train, or oracle' >&2
    exit 2
fi
cp "$dataset/generation.json" "$work/results/generation.json"

for variant in rgb2 rgb3; do
    train_variant "$variant" "$work/input/warm-act"
done

for variant in rgb2 rgb3; do
    python experiments/camera_rig.py evaluate "$work/$variant/checkpoints/last/pretrained_model" \
        "$roster" "$work/results/$variant" >"$work/results/eval-$variant.log" 2>&1
done
if [[ ! -s $work/results/legacy/held.json || ! -s $work/results/legacy/full.json ]]; then
    python experiments/camera_rig.py evaluate "$work/input/warm-act" "$roster" "$work/results/legacy" \
        >"$work/results/eval-legacy.log" 2>&1
fi
python experiments/camera_rig.py compare "$work/results"
