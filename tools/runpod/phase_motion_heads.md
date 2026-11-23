# Q phase motion heads

The experimental checkpoint keeps the incumbent Q processor, encoder, transformer, anchors, joint-target branch, controller and routing. Its linear readout clones the 35 command and anchor rows into five blocks for idle/stage, pick, turn, place and compression. It adds five zero-initialized role logits and preserves the five joint-target rows. Traced roles select the supervised block in training. The role argmax chooses each command in inference from the same RGB, measured joints and executed history.

Use the existing 435-episode corpus to test the readout with the exact corpus already used for matched Q experiments. Its 451,869 frames include both full trajectories and corrections. The 6k and 12k saves at batch 16 correspond to approximately 0.21 and 0.42 frame-epochs. Report both fixed checkpoints on validation and keep the independent test set held out.

## Preflight and fit

Run from the existing `/workspace/so101-diamond` worker. `src` must point to an isolated tree based on `0f1ad3a` with the phase-motion initializer, trainer and updated `record_training.py`. Use the existing budget watchdog and serial training lock. The commands assume an unused run directory and LeRobot 0.7.0.

```bash
set -euo pipefail
cd /workspace/so101-diamond
root=$PWD
src="$root/source-phase-motion-heads-round8"
run="$root/runs/q-phase-motion-heads-12k-round8"
py="$root/venv/bin/python"
q="$root/input/baseline/q"
input="$root/data-video-mixed-recovery"
data="$input/dataset"
labels="$input/labels"
export PYTHONPATH="$src/src:$src/scripts:$src/tools/runpod"
export TORCH_HOME="$root/input/torch-cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LEROBOT_VIDEO_DECODER_CACHE_SIZE=128 PYTHONUNBUFFERED=1
read -r stop_at stop_pid </tmp/so101-guard/armed
kill -0 "$stop_pid"
(( $(date +%s) + 5500 < stop_at ))
(( $(df --output=avail -B1 "$root" | tail -1) > 1000000000 ))

sha256sum -c <<'EOF'
aacd3921f24712b6c254e4d20efca2828397fa96eab8cff67b79a4f2c2305392  data-video-mixed-recovery/dataset/meta/info.json
f841e5d789d436309c24204c7fb75a36102a86c1499c26804babcccc01ff70b0  data-video-mixed-recovery/dataset/meta/stats.json
810e73b9ebfbfd1231b00592b133983d53d0001f95ed43034bcaee4a5bd14898  data-video-mixed-recovery/labels/motions.npz
8afc20198d675de049a4c61d74f3138b54ec81a4ed4e376c35207bddbc482488  data-video-mixed-recovery/labels/joint-history.npy
4e029104112ec054e4f2ba52c6b5fe6f7618e758cccb672a88dce0a5460c8d70  data-video-mixed-recovery/labels/active-phases.npy
952ad93bd2845d2c53e1d6a7bcab3d88f165746148c22b733f851042ad0372e9  data-video-mixed-recovery/training-seeds.json
c76e53822707f222ed93df5928ef11d25c59af27e17c5a851c63b9b05583497d  input/baseline/q/config.json
21c3c190a99fe017c077d6f44bb87fe4484e808336d11b5294c9a9461e998a57  input/baseline/q/model.safetensors
5a4ecdf058f391f0f4975231578ef0d8887bc17af892c2158f6bc7b636ee0c74  input/baseline/q/policy_preprocessor.json
419ae568e0ee5ffd305bbc19e0e9515ad5213dcb9a7530ecd630c16a66284625  input/baseline/q/policy_postprocessor.json
bd0a2751d1492226ec6bfb547a9a8f7ca8520cdcd3b63f746a7443d14b6bdb89  input/baseline/q/policy_postprocessor_step_0_unnormalizer_processor.safetensors
50a59fbcafd45336c65a192e635c4a7b330b0b7d43b4b45e654776b33bbb411b  input/baseline/q/policy_preprocessor_step_3_normalizer_processor.safetensors
EOF

"$py" - "$data" "$labels" <<'PY'
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

data, labels = map(Path, sys.argv[1:])
assert version("lerobot") == "0.7.0"
info = json.loads((data / "meta/info.json").read_text())
assert (info["total_episodes"], info["total_frames"]) == (435, 451869)
assert set(info["splits"]) == {"train"}
assert all(info["features"][name]["shape"] == [6] for name in ("action", "observation.state"))
assert all(info["features"][f"observation.images.{key}"]["dtype"] == "video"
           for key in ("overhead", "oblique"))
phases = np.load(labels / "active-phases.npy", mmap_mode="r")
history = np.load(labels / "joint-history.npy", mmap_mode="r")
assert phases.shape == (451869, 2) and history.shape == (451869, 3, 6)
with np.load(labels / "motions.npz", allow_pickle=False) as macros:
    starts, stops = macros["start"], macros["stop"]
    assert len(starts) == 41455 and starts[0] == 0 and stops[-1] == 451869
    assert np.array_equal(starts[1:], stops[:-1])
    print("Task-phase counts at macro anchors", np.unique(phases[starts, 1], return_counts=True))
PY

mkdir "$run"
"$py" "$src/scripts/init_phase_motion_heads.py" "$q" "$run/warm" \
    --parity-dataset "$data" --parity-joint-history "$labels/joint-history.npy" \
    --parity-motions "$labels/motions.npz" | tee "$run/warm-parity.log"

flock "$root/transport/.serial-act-train.lock" "$py" \
    "$src/tools/runpod/train_phase_motion_heads.py" "$run" "$q" \
    --config_path="$src/configs/pose_act_waypoint.json" \
    --dataset.root="$data" --dataset.video_backend=torchcodec \
    --dataset.image_transforms.enable=false --policy.path="$run/warm" \
    --policy.motion_labels_path="$labels/motions.npz" \
    --policy.joint_history_path="$labels/joint-history.npy" \
    --policy.active_phase_labels_path="$labels/active-phases.npy" \
    --policy.optimizer_lr=0.0002 --policy.optimizer_weight_decay=0 \
    --policy.push_to_hub=false --accelerator.mixed_precision=bf16 \
    --output_dir="$run/policy" --steps=12000 --save_freq=6000 \
    --batch_size=16 --num_workers=2 --log_freq=100 --seed=2329 \
    2>&1 | tee "$run/train.log"
```

The initializer checks every copied row and FP32 affine equivalence. It also runs both loaded policies on the same first video frame, saved joint history and exact executed-motion prehistory. Compare commands including joint targets, inferred poses and phase logits at `rtol=1e-5`, `atol=2e-6` before fitting. The report `phase-motion-checkpoints.json` verifies frozen Q tensors, frozen auxiliary rows, and the native optimizer state on both saves. The shared recorder writes `loss.json` at the configured 100-step interval and lists verified saves in `checkpoints.json`. Only train on the `warm` checkpoint with a fresh optimizer. Each `deployment_model` uses the exact original Q processors and config with the phase-readout flag enabled. Saved `pretrained_model` and `training_state` provide native resume.

To continue an interrupted 12k run from its verified 6k save, reuse the same source, data hashes and environment. Use the native training checkpoint path and the same wrapped optimizer. The recorder keeps the existing records through the verified checkpoint and records subsequent steps again as they are executed.

```bash
flock "$root/transport/.serial-act-train.lock" "$py" \
    "$src/tools/runpod/train_phase_motion_heads.py" "$run" "$q" \
    --resume-checkpoint "$run/policy/checkpoints/006000" \
    2>&1 | tee "$run/resume-006000.log"
```

## Paired validation

Use the same pinned B1 evaluator and unchanged controls for Q, 6k and 12k. Keep Q's compression, recovery, final-correction and optical reroute checkpoints. The commands use 12 starts per domain in previously unused validation ranges. The mixed schedule balances the three face groups and two arm profiles within each domain. Verify the ranges against the active validation ledger before running.

```bash
evalsrc="$root/source-native-staged-grasp-recovery-round8"
export PYTHONPATH="$evalsrc/src:$evalsrc/scripts"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
for role in q 006000 012000; do
    bundle="$root/input/baseline"
    if [[ "$role" != q ]]; then
        bundle="$run/actors-$role"
        mkdir "$bundle"
        ln -s "$run/policy/checkpoints/$role/deployment_model" "$bundle/q"
        for model in recovery compression final-correction; do
            ln -s "$root/input/baseline/$model" "$bundle/$model"
        done
    fi
    for domain_offset in grid:811500 continuous:821500; do
        domain=${domain_offset%:*}
        offset=${domain_offset#*:}
        "$py" "$evalsrc/scripts/evaluate_seating_repair_pilot.py" evaluate "$bundle" \
            --mode off --recover-after-staged-grasp --domain "$domain" \
            --split validation --seed-offset "$offset" --episodes 12 \
            --carried-yaw-checkpoint "$root/runs/carried-pose-geometry-156/rgb-q.safetensors" \
            --staged-slots-checkpoint "$root/runs/staged-slots-video-156/rgb-q.safetensors" \
            --slot-feasibility-checkpoint "$root/runs/scaled-slot-feasibility-fit/rgb-and-joints.safetensors" \
            --report "$run/$role-$domain.json" > "$run/$role-$domain.log" 2>&1
    done
done
```

Match seed, domain, starting face and arm profile. Compare paired strict assembly success, unique lifted cubes, peak staging pose count, contact-controller rejections and compression handoffs. A flat assembly score with improved pickup diagnostics identifies only a local gain. A new best candidate needs a subsequent independent evaluation.
