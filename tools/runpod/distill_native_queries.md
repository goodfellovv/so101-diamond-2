# Paired native query distillation

This training-only experiment starts from the verified incumbent Q. The export supplies raw output from strict successful native B1 trajectories and only trains the contiguous, fully executed primary-query prefixes certified by the exporter. The 12 P108-only successes contribute targets. Twelve matched Q successes preserve existing behavior and two separate Q families are reserved for open-loop control checks.

## Input and checkpoint contract

Use the atomic `so101_paired_native_q_queries_v1` export. Its `receipt.json` identifies the train-only paired admission, source reports, exact actor artifacts and per-file SHA‑256/byte counts. `queries.json` identifies the seed family, partition, observed query tick, raw observation hash and completed macro spans. All arrays have the same leading dimension `N`.

| File | Type and shape after `N` |
|---|---|
| `rgb.npy` | `uint8 [2,144,144,3]`, overhead then oblique |
| `joints.npy` | `float32 [6]`, measured radians |
| `joint-history.npy` | `float32 [3,6]`, ages 16, 8 and 4 |
| `motion-history.npy` | `float32 [2,21]`, executed native motions |
| `proposals.npy` | `float32 [10,25]`, resolved native output before controller adjustments |
| `mask.npy` | `bool [10]`, contiguous valid prefix with at most six issued commands |
| `actor.npy` | `uint8`, 0 for Q and 1 for P108 |

Loss uses the native two-logit kind margin, normalized world XYZ and the signed orthonormal frame. Both primitives use log-settle targets. A spatial `PoseMove` uses jaw radians and log-move ticks. A Cartesian line uses log-speed and preserves the native jaw. The action head's kind, jaw, endpoint, orientation and timing rows can change. The query/grasp gates, anchor selection, five joint-target rows, observation and target encoders, and transformer remain frozen. Native inference still uses Q's original config and processors.

## Single fixed fit

Point `src` at `0f1ad3a` with the trainer and point `queries` at the verified export directory. Use a new run directory. The trainer verifies the complete receipt and B1-sized warm parity on untouched Q families before opening the run. The fixed schedule is 1200 steps, batch 16, AdamW `1e-5`, four draws per actor/domain with uniform seed-family sampling and a 2:1 Q preservation loss. Use the existing GPU watchdog and training lock.

```bash
set -euo pipefail
cd /workspace/so101-diamond
root=$PWD
src="$root/source-paired-native-query-distill-round8"
py="$root/venv/bin/python"
q="$root/input/baseline/q"
queries="$root/runs/native-paired-query-export-round8/dataset"
run="$root/runs/native-paired-query-distill-1200-round8"
export PYTHONPATH="$src/src:$src/tools/runpod"
export TORCH_HOME="$root/input/torch-cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
read -r stop_at stop_pid </tmp/so101-guard/armed
kill -0 "$stop_pid"
(( $(date +%s) + 2400 < stop_at ))
(( $(df --output=avail -B1 "$root" | tail -1) > 800000000 ))
test -s "$queries/receipt.json"
flock "$root/transport/.serial-act-train.lock" nice -n 14 "$py" \
    "$src/tools/runpod/distill_native_queries.py" "$queries" "$q" "$run"
```

`loss.json` records measured 100-step means for total, Q and P108 losses. `schedule.json` records the warm Q-control check. At steps 600 and 1200, the trainer checks the unchanged tensors against Q byte-for-byte and atomically commits a native inference `pretrained_model`, native LeRobot AdamW state, and the RNG state for the query sampler. `checkpoints.json` marks completed saves.

Each checkpoint directory contains `q-control.json`, which reports endpoint, signed orientation, kind and jaw drift on the two untouched families. Benchmark the predeclared `policy/checkpoints/001200/pretrained_model` as `q` in a separate B1 actor bundle with the original `compression`, `recovery` and `final-correction` checkpoints. The 600-step save is retained for recovery. The optimizer artifact belongs to this query training loop.

Verify the final checkpoint against Q on one paired, unseen validation cohort. Keep the same B1 controller, RGB rerouter, recovery and compaction rules and 3600-tick horizon in each arm. Report paired strict successes and losses, with physical lifts and staging progress as secondary measurements. Keep the independent test set outside checkpoint selection.
