#!/usr/bin/env bash
set -euo pipefail
root=/workspace/so101-diamond
run="$root/runs/native-recovery-suffix-independent48-round8"
src="$root/source-native-recovery-suffix-independent48-round8"
base="$root/input/baseline"
native="$root/runs/native-paired-success-admission96-round8"
validation="$root/runs/native-recovery-suffix-validation32-round8/summary.json"
witness="$root/runs/native-recovery-suffix-independent48-witness-round8"
old_witness="$root/runs/retained-stage-progress-independent120-witness-round8/queue.sh"
py="$root/venv/bin/python"
app="$src/scripts/pilot_native_recovery_suffix_pair.py"
read -r stop_at stop_pid </tmp/so101-guard/armed
kill -0 "$stop_pid"
(( $(date +%s) + 3120 < stop_at ))
(( $(df --output=avail -B1 "$root" | tail -1) > 350000000 ))

cd "$src"
sha256sum -c - <<HASH
fcf8d69196f9ed9353e562c26af0b0fc715a98fd35422b46e4fcbb14d87ffc9e  scripts/pilot_native_recovery_second_row.py
edb61888778fd87db692603e2cc6d69639a424a205e2bef281981b2ae9cc867a  scripts/pilot_native_recovery_suffix_pair.py
540068f19924a790d51f86790a70aab1a4c1c5ad827a13b2d2c8cdf765b105fe  $old_witness
HASH
export PYTHONPATH="$src/src:$src/scripts"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_HOME="$root/input/torch-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
common=(--fixed-test48 --qualified-validation "$validation"
        --prior-seeds "$native/seed-exclusions.json"
        --proof "$root/runs/native-recovery-second-row-paired6-round8/summary.json"
        --suffix-proof "$root/runs/native-recovery-suffix-paired6-round8/summary.json")
mkdir "$run"
cp source-revision.txt "$run/"
"$py" -u "$app" preflight "${common[@]}" >"$run/preflight.json"

mkdir "$witness"
sed -E \
    -e "s|^run=.*|run=\"$witness\"|" \
    -e 's/940500, 940530/974600, 974612/' \
    -e 's/950500, 950530/976600, 976612/' \
    -e 's/\b30\b/12/g' -e 's/\b60\b/24/g' -e 's/\b120\b/48/g' \
    "$old_witness" >"$witness/queue.sh"
bash -n "$witness/queue.sh"
CUDA_VISIBLE_DEVICES='' timeout -s TERM -k 20s 7m bash "$witness/queue.sh" >"$witness/queue.log" 2>&1
"$py" - "$witness/summary.json" <<'PY'
import json, sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_bytes())
if report["split"] != "test" or not report["feasibility_only"] or report["episodes"] != 48 or report["feasible"] != 48:
    raise SystemExit("The fixed 48-family physical feasibility witness did not pass")
PY

lane() {
    local domain=$1 arm
    for arm in one-row suffix; do
        timeout -s TERM -k 20s 20m "$py" -u "$app" evaluate "$base" "$run/$domain-$arm.json" \
            --domain "$domain" --arm "$arm" "${common[@]}" --witness "$witness/$domain.json" \
            --native-actors "$native/grid/report.json" \
            --carried-yaw-checkpoint "$root/runs/carried-pose-geometry-156/rgb-q.safetensors" \
            --staged-slots-checkpoint "$root/runs/staged-slots-video-156/rgb-q.safetensors" \
            --slot-feasibility-checkpoint "$root/runs/scaled-slot-feasibility-fit/rgb-and-joints.safetensors" \
            >>"$run/$domain-$arm.log" 2>&1
    done
    "$py" -u "$app" verify "$run/$domain-one-row.json" "$run/$domain-suffix.json" \
        "$run/$domain-verified.json" --qualified-validation "$validation" --witness "$witness/$domain.json" \
        >>"$run/$domain-verify.log" 2>&1
}
lane grid & grid=$!
lane continuous & continuous=$!
status=0
wait "$grid" || status=$?
wait "$continuous" || status=$?
(( status == 0 ))

"$py" -u - "$run" "$witness/summary.json" <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json, sys

from native_held_release import write_json

root, witness = map(Path, sys.argv[1:])
total, domains, qualification = Counter(), {}, set()
for domain in ("grid", "continuous"):
    raw = (root / f"{domain}-verified.json").read_bytes()
    receipt = json.loads(raw)
    assert receipt["split"] == "test" and receipt["domain"] == domain and receipt["official_score_eligible"]
    assert receipt["counts"]["episodes"] == 24
    domains[domain] = receipt | {"verification_sha256": sha256(raw).hexdigest()}
    total.update(receipt["counts"])
    qualification.add(receipt["qualified_validation_sha256"])
assert len(qualification) == 1
assert total["episodes"] == 48 and total["suffix_strict"] - total["one_row_strict"] == total["gains"] - total["losses"]
write_json(root / "paired.json", dict(
    split="test", objective="assembly", official_score_eligible=True, overall=dict(total), domains=domains,
    feasibility=json.loads(witness.read_bytes()), feasibility_sha256=sha256(witness.read_bytes()).hexdigest(),
))
print(json.dumps(total))
PY
