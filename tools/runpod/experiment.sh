#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
checkout=$(cd -- "$here/../.." && pwd)
python=${SO101_PYTHON:-python3}
export PYTHONPATH="$checkout/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export OPENBLAS_NUM_THREADS=${SO101_CPU_THREADS:-1} OMP_NUM_THREADS=${SO101_CPU_THREADS:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS PYTHONUNBUFFERED=1

usage() {
    cat <<'EOF'
Usage (all paths absolute):
  experiment.sh train BUNDLE DATA LABELS WARM RUN_DIR
  experiment.sh snapshots BUNDLE WARM CANDIDATE RUN_DIR FIXTURE_ROOT...
  experiment.sh pilot BUNDLE CANDIDATE RUN_DIR GRID_OFFSET CONTINUOUS_OFFSET EPISODES_PER_DOMAIN
  experiment.sh fresh BUNDLE CANDIDATE RUN_DIR GRID_OFFSET CONTINUOUS_OFFSET 120

BUNDLE contains q, compression, recovery and final-correction. LABELS contains
motions.npz, joint-history.npy and active-phases.npy from the full aligned data.
Use a separate RUN_DIR per training run and per evaluated checkpoint/routing
configuration. Repeat an interrupted evaluation with its original arguments.

                         Split         Per domain   Total   Fresh gate
  pilot (screen)         validation            12      24           20
  pilot (extended)       validation            24      48           40
  fresh                  test                 120     240            —

SO101_STEPS=10000, SO101_SAVE_FREQ=2000, SO101_LOG_FREQ=100, SO101_BATCH_SIZE=32,
SO101_NUM_WORKERS=4, SO101_TEACHER_PROBABILITY=0.5, SO101_LR=0.000012,
SO101_BACKBONE_LR=0.000003, SO101_SEED=2026, SO101_PRECISION=bf16,
SO101_EVAL_WORKERS=2 (concurrent domains, 1 or 2), SO101_CPU_THREADS=1,
SO101_EVAL_SHARDS_PER_DOMAIN=1 (1 to 3), and SO101_PYTHON=python3.
Use SO101_TEACHER_PROBABILITY=soft for the continuous active-target weights.
SO101_HELD_POSE_LOSS_WEIGHT and SO101_SINGLE_HELD_PEAK override held-cube perception.
SO101_MOTION_COMMAND_HORIZON=6 limits the main motion loss to the first six predictions.
SO101_VIDEO_BACKEND=pyav selects the decoder for video-backed datasets.
SO101_EVAL_ACTOR=midpoint (default) or primary selects the actor under test.
SO101_MIDPOINT_CADENCE=3, SO101_MIDPOINT_STALL_TICKS=350,
SO101_MIDPOINT_TICKS=800, SO101_MIDPOINT_EXIT_POSES=primary,
SO101_SNAPSHOT_STEPS=1800. SO101_MID_DAGGER_PROBE overrides the snapshot script.
SO101_PILOT_EPISODES=12 or 24 selects a fresh gate report (prefers 24 if found).
SO101_MIN_PILOT_GAIN=1 sets the minimum net gain in strict paired successes.
SO101_FRESH_OVERRIDE_REASON records the reason for an independent estimate
below the pilot success threshold. Positive paired strict gains remain required.
EOF
}

die() { printf '%s\n' "$*" >&2; exit 2; }

absolute() {
    local path
    for path in "$@"; do
        [[ "$path" == /* ]] || die "Expected an absolute path: $path"
    done
}

checkpoint() {
    absolute "$1"
    [[ -s "$1/model.safetensors" && -s "$1/config.json" ]] || die "Missing checkpoint: $1"
}

bundle_check() {
    local actor
    for actor in q compression recovery final-correction; do checkpoint "$1/$actor"; done
}

train() {
    [[ $# == 5 ]] || die 'Expected BUNDLE DATA LABELS WARM RUN_DIR. See --help.'
    local bundle=$1 data=$2 labels=$3 warm=$4 run=$5 file
    absolute "$bundle" "$data" "$labels" "$warm" "$run"
    bundle_check "$bundle"
    checkpoint "$warm"
    for file in "$data/meta/info.json" "$labels"/{motions.npz,joint-history.npy,active-phases.npy}; do
        [[ -s "$file" ]] || die "Missing training input: $file"
    done
    mkdir -p -- "$run"
    (set -o noclobber; : > "$run/train.log") || die "Training already started in $run"
    local teacher=${SO101_TEACHER_PROBABILITY:-0.5}
    if [[ "$teacher" == soft ]]; then teacher=null; fi
    local -a policy_overrides=()
    if [[ -n ${SO101_HELD_POSE_LOSS_WEIGHT:-} ]]; then
        policy_overrides+=(--policy.dense_held_pose_loss_weight="$SO101_HELD_POSE_LOSS_WEIGHT")
    fi
    if [[ -n ${SO101_SINGLE_HELD_PEAK:-} ]]; then
        policy_overrides+=(--policy.dense_single_held_peak="$SO101_SINGLE_HELD_PEAK")
    fi
    if [[ -n ${SO101_MOTION_COMMAND_HORIZON:-} ]]; then
        policy_overrides+=(--policy.motion_command_horizon="$SO101_MOTION_COMMAND_HORIZON")
    fi
    local -a video=()
    if [[ -n ${SO101_VIDEO_BACKEND:-} ]]; then
        video+=(--dataset.video_backend="$SO101_VIDEO_BACKEND")
    fi
    cd -- "$checkout"
    "$python" "$here/record_training.py" "$run" \
        --config_path=configs/pose_act_waypoint.json \
        --dataset.root="$data" "${video[@]}" --policy.path="$warm" \
        --policy.motion_labels_path="$labels/motions.npz" \
        --policy.joint_history_path="$labels/joint-history.npy" \
        --policy.active_phase_labels_path="$labels/active-phases.npy" \
        --policy.active_target_teacher_probability="$teacher" \
        "${policy_overrides[@]}" \
        --policy.optimizer_lr="${SO101_LR:-0.000012}" \
        --policy.optimizer_lr_backbone="${SO101_BACKBONE_LR:-0.000003}" \
        --policy.push_to_hub=false --accelerator.mixed_precision="${SO101_PRECISION:-bf16}" \
        --output_dir="$run/policy" --steps="${SO101_STEPS:-10000}" \
        --save_freq="${SO101_SAVE_FREQ:-2000}" --log_freq="${SO101_LOG_FREQ:-100}" \
        --batch_size="${SO101_BATCH_SIZE:-32}" --num_workers="${SO101_NUM_WORKERS:-4}" \
        --seed="${SO101_SEED:-2026}" 2>&1 | tee -a "$run/train.log"
}

snapshots() {
    (( $# >= 5 )) || die 'Expected BUNDLE WARM CANDIDATE RUN_DIR FIXTURE_ROOT...'
    local bundle=$1 warm=$2 candidate=$3 run=$4 root
    shift 4
    absolute "$bundle" "$run" "$@"
    bundle_check "$bundle"
    checkpoint "$warm"
    checkpoint "$candidate"
    local probe=${SO101_MID_DAGGER_PROBE:-$checkout/scripts/probe_mid_dagger.py}
    local cadence=${SO101_MIDPOINT_CADENCE:-3}
    [[ -s "$probe" ]] || die "Missing exact-snapshot evaluator: $probe"
    for root in "$@"; do
        [[ -f "$root" || -s "$root/generation.json" ]] || die "Missing fixture manifest: $root"
    done
    mkdir -p -- "$run"
    exec 9> "$run/.snapshots.lock"
    flock -n 9 || die "Snapshot evaluation already running in $run"
    "$python" "$probe" "$warm" "$candidate" "$@" \
        --baseline-motions-per-query "$cadence" --candidate-motions-per-query "$cadence" \
        --staged-checkpoint "$bundle/compression" --max-steps "${SO101_SNAPSHOT_STEPS:-1800}" \
        --report "$run/.snapshots.json.partial" 2>&1 | tee "$run/snapshots.log"
    mv -f -- "$run/.snapshots.json.partial" "$run/snapshots.json"
}

score_reports() {
    "$python" - "$@" <<'PY'
import json
import sys
from pathlib import Path

action, directory, bundle, candidate, cadence, ticks, stall, exit_poses, actor, *args = sys.argv[1:]
directory = Path(directory)
settings = dict(bundle=bundle, candidate=candidate, cadence=int(cadence), ticks=int(ticks),
                stall_ticks=int(stall), exit_poses=exit_poses, actor=actor)
if action == "gate":
    count, min_gain, override = args
    report = json.loads((directory / "paired.json").read_text())
    if report["settings"] != settings or report["split"] != "validation":
        raise SystemExit("Fresh requires a pilot with the same candidate, bundle and routing settings")
    row = report["overall"]
    if row["episodes"] != 2 * int(count) or row["gains"] - row["losses"] < int(min_gain):
        raise SystemExit(f"Fresh requires a completed pilot with at least {min_gain} net strict wins")
    if 6 * row["candidate_successes"] < 5 * row["episodes"] and not override.strip():
        raise SystemExit("Fresh gate requires 20/24 or 40/48 strict successes on the pilot")
    sys.exit(0)

split, grid, continuous, count, override = args
count = int(count)
conditions = ("domain", "seed", "group", "arm_profile")
domains = {}
for domain, offset in (("grid", int(grid)), ("continuous", int(continuous))):
    baseline, improved = (
        json.loads((directory / f"{domain}-{role}.json").read_text())["episodes"]
        for role in ("baseline", "candidate")
    )
    pairs = list(zip(baseline, improved, strict=True))
    base = 1_000_000 if split == "validation" else 2_000_000
    expected = list(range(base + offset, base + offset + count))
    if [ep["seed"] for ep in baseline] != expected or any(
        a["domain"] != domain or any(a[key] != b[key] for key in conditions) for a, b in pairs
    ):
        raise SystemExit(f"Expected paired initial conditions and {count} {split} seeds in {domain}")
    domains[domain] = {
        "episodes": len(pairs),
        "baseline_successes": sum(a["success"] for a, _ in pairs),
        "candidate_successes": sum(b["success"] for _, b in pairs),
        "gains": sum(b["success"] and not a["success"] for a, b in pairs),
        "losses": sum(a["success"] and not b["success"] for a, b in pairs),
        "baseline_reached_four_staging_poses": sum(
            a["peak_cubes_in_staging_tolerance"] == 4 for a, _ in pairs
        ),
        "candidate_reached_four_staging_poses": sum(
            b["peak_cubes_in_staging_tolerance"] == 4 for _, b in pairs
        ),
        "candidate_midpoint_interventions": sum(
            len(b.get("midpoint_recovery_intervals", ())) for _, b in pairs
        ),
    }
overall = {key: sum(row[key] for row in domains.values()) for key in domains["grid"]}
report = dict(settings=settings, split=split, seed_offsets=dict(grid=int(grid),
              continuous=int(continuous)), domains=domains, overall=overall)
if override:
    report["fresh_override_reason"] = override
text = json.dumps(report, indent=2) + "\n"
partial = directory / ".paired.json.partial"
partial.write_text(text)
partial.replace(directory / "paired.json")
print(text, end="")
PY
}

evaluate_domain() {
    local domain=$1 offset=$2 episodes=$3 prefix=$4 role output checkpoint
    local -a midpoint=(--midpoint-recovery-checkpoint "$candidate"
        --midpoint-recovery-motions-per-query "$cadence" --midpoint-recovery-ticks "$ticks"
        --midpoint-stall-ticks "$stall" --midpoint-recovery-exit-poses "$exit_poses"
        --audit-midpoint-staging)
    for role in baseline candidate; do
        output="$prefix-$role"
        [[ -s "$output.json" || -s "$directory/$domain-$role.json" ]] && continue
        local -a extra=()
        checkpoint="$bundle/q"
        if [[ "$role" == candidate ]]; then
            case "$actor" in
                midpoint) extra=("${midpoint[@]}") ;;
                primary) checkpoint="$candidate" ;;
            esac
        fi
        "$python" -c 'from so101_diamond.cli import main; main()' evaluate-motion \
            "$checkpoint" --device cuda --domain "$domain" --split "$split" --seed-offset "$offset" \
            --episodes "$episodes" --group mixed --objective assembly --max-steps 3600 \
            --batch-size 1 --motions-per-query 6 --staged-checkpoint "$bundle/compression" \
            --staged-motions-per-query 3 --staged-yaw-tolerance-deg 30 --staged-release-gate required \
            --recover-gripper --recover-upward-line --assembly-recovery-checkpoint "$bundle/recovery" \
            --assembly-recovery-motions-per-query 3 --assembly-recovery-before-first-stage \
            --late-assembly-checkpoint "$bundle/final-correction" --late-assembly-motions-per-query 3 \
            "${extra[@]}" --report "$output.json.partial" > "$output.log" 2>&1 || return
        mv -f -- "$output.json.partial" "$output.json" || return
    done
}

evaluate_domain_shards() {
    local domain=$1 offset=$2
    if (( shards == 1 )); then
        evaluate_domain "$domain" "$offset" "$count" "$directory/$domain"
        return
    fi

    local shard start end length prefix pid status=0
    local -a pids=() prefixes=()
    mkdir -p -- "$directory/shards"
    for (( shard = 0; shard < shards; shard++ )); do
        # Each new evaluator starts the mixed group cycle at blue_up.
        start=$(( 3 * ((count / 3) * shard / shards) ))
        end=$(( 3 * ((count / 3) * (shard + 1) / shards) ))
        length=$(( end - start ))
        prefix="$directory/shards/$domain-$(( offset + start ))-$length"
        prefixes+=("$prefix")
        evaluate_domain "$domain" "$(( offset + start ))" "$length" "$prefix" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
    (( status == 0 )) || return "$status"
    MUJOCO_GL=disable "$python" "$here/merge_eval_reports.py" "$directory" "$domain" "$split" "$offset" "$count" \
        "$bundle" "$candidate" "$actor" "${prefixes[@]}"
}

evaluate() {
    local mode=$1
    shift
    [[ $# == 6 ]] || die 'Expected BUNDLE CANDIDATE RUN_DIR GRID_OFFSET CONTINUOUS_OFFSET EPISODES_PER_DOMAIN.'
    local bundle=$1 candidate=$2 run=$3 grid=$4 continuous=$5 count=$6
    absolute "$bundle" "$run"
    bundle_check "$bundle"
    checkpoint "$candidate"
    [[ "$grid" =~ ^(0|[1-9][0-9]*)$ && "$continuous" =~ ^(0|[1-9][0-9]*)$ ]] \
        || die 'Expected nonnegative integer seed offsets.'
    local cadence=${SO101_MIDPOINT_CADENCE:-3} ticks=${SO101_MIDPOINT_TICKS:-800}
    local stall=${SO101_MIDPOINT_STALL_TICKS:-350} exit_poses=${SO101_MIDPOINT_EXIT_POSES:-primary}
    local workers=${SO101_EVAL_WORKERS:-2} shards=${SO101_EVAL_SHARDS_PER_DOMAIN-1}
    local override='' split directory
    local actor=${SO101_EVAL_ACTOR:-midpoint}
    [[ "$workers" == 1 || "$workers" == 2 ]] || die 'SO101_EVAL_WORKERS must be 1 or 2.'
    [[ "$shards" =~ ^[1-3]$ ]] || die 'SO101_EVAL_SHARDS_PER_DOMAIN must be 1, 2, or 3.'
    [[ "$actor" == midpoint || "$actor" == primary ]] || die 'Invalid SO101_EVAL_ACTOR mode.'
    local -a settings=("$bundle" "$candidate" "$cadence" "$ticks" "$stall" "$exit_poses" "$actor")
    if [[ "$mode" == pilot ]]; then
        [[ "$count" == 12 || "$count" == 24 ]] || die 'Pilot requires 12 or 24 episodes per domain.'
        split=validation
        directory="$run/pilot-$((count * 2))"
    else
        [[ "$count" == 120 ]] || die 'Fresh requires 120 episodes per domain.'
        local pilot=${SO101_PILOT_EPISODES:-12} min_gain=${SO101_MIN_PILOT_GAIN:-1}
        if [[ -z "${SO101_PILOT_EPISODES:-}" && -s "$run/pilot-48/paired.json" ]]; then pilot=24; fi
        [[ "$pilot" == 12 || "$pilot" == 24 ]] || die 'SO101_PILOT_EPISODES must be 12 or 24.'
        [[ "$min_gain" =~ ^[1-9][0-9]*$ ]] || die 'SO101_MIN_PILOT_GAIN must be a positive integer.'
        override=${SO101_FRESH_OVERRIDE_REASON:-}
        score_reports gate "$run/pilot-$((pilot * 2))" "${settings[@]}" "$pilot" "$min_gain" "$override"
        split=test
        directory="$run/fresh-240"
        (( grid + count <= continuous || continuous + count <= grid )) \
            || die 'Use non-overlapping test seed ranges for grid and continuous.'
    fi
    (( grid + count <= 1000000 && continuous + count <= 1000000 )) || die 'Seed range exceeds split.'
    mkdir -p -- "$directory"
    exec 9> "$directory/.lock"
    flock -n 9 || die "Evaluation already running in $directory"
    printf '%s\n' "${settings[@]}" "$split" "$grid" "$continuous" "$count" "$override" \
        > "$directory/.arguments.partial"
    if [[ -f "$directory/arguments.txt" ]]; then
        local same=true
        cmp -s -- "$directory/arguments.txt" "$directory/.arguments.partial" || same=false
        rm -- "$directory/.arguments.partial"
        "$same" || die "Use a new RUN_DIR for different evaluation arguments: $directory"
    else
        mv -- "$directory/.arguments.partial" "$directory/arguments.txt"
    fi

    if [[ "$workers" == 1 ]]; then
        evaluate_domain_shards grid "$grid"
        evaluate_domain_shards continuous "$continuous"
    else
        local a b status=0
        evaluate_domain_shards grid "$grid" & a=$!
        evaluate_domain_shards continuous "$continuous" & b=$!
        wait "$a" || status=$?
        wait "$b" || status=$?
        (( status == 0 )) || return "$status"
    fi
    score_reports pair "$directory" "${settings[@]}" "$split" "$grid" "$continuous" "$count" "$override"
}

case "${1:-}" in
    train) shift; train "$@" ;;
    snapshots) shift; snapshots "$@" ;;
    pilot|fresh) evaluate "$@" ;;
    -h|--help) usage ;;
    *) usage >&2; exit 2 ;;
esac
