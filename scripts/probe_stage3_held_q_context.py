"""Pair one first-query motion-history mask with unchanged Q on exact stage-three train holds."""

import argparse
import json
from hashlib import file_digest, sha256
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from native_held_release import _check_policy, _held_geometry, _read_start, write_json

from so101_diamond.expert import Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _PlacementScore
from so101_diamond.joint_history import JOINT_HISTORY
from so101_diamond.learning import SPLIT_SIZE, _load_act
from so101_diamond.macro_rollout import _LiftScore, _MacroRollout, _predict_macros
from so101_diamond.motion_context import DESIRED_STAGING_SLOT, MOTION_HISTORY
from so101_diamond.recovery import _integration, _restore
from so101_diamond.sim import DiamondSim

MANIFEST_SHA = "9684d6adfe0b1384585358cc6ab5fc900460cc9892daee99fb6cccc02dc1272a"
Q_FILES = {
    "config.json": "c76e53822707f222ed93df5928ef11d25c59af27e17c5a851c63b9b05583497d",
    "model.safetensors": "21c3c190a99fe017c077d6f44bb87fe4484e808336d11b5294c9a9461e998a57",
    "policy_postprocessor.json": "419ae568e0ee5ffd305bbc19e0e9515ad5213dcb9a7530ecd630c16a66284625",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors":
        "bd0a2751d1492226ec6bfb547a9a8f7ca8520cdcd3b63f746a7443d14b6bdb89",
    "policy_preprocessor.json": "5a4ecdf058f391f0f4975231578ef0d8887bc17af892c2158f6bc7b636ee0c74",
    "policy_preprocessor_step_3_normalizer_processor.safetensors":
        "50a59fbcafd45336c65a192e635c4a7b330b0b7d43b4b45e654776b33bbb411b",
}
CADENCE = 6
LIMIT = 220
MAX_DRY_QUERIES = 32


def _array_sha(value):
    return sha256(np.asarray(value).tobytes()).hexdigest()


def _inputs(manifest):
    raw = manifest.read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected the sealed native Q stage-three train manifest")
    data = json.loads(raw)
    rows = data["episodes"]
    if (
        data["split"] != "train" or data["outcome"] != "native_q_held_place"
        or len(rows) != 14 or len({row["seed"] for row in rows}) != len(rows)
        or set(data["training_seeds"]) != {row["seed"] for row in rows}
    ):
        raise ValueError("Unexpected native train held cohort")
    native = {trial["seed"]: trial for trial in data["trials"]}
    for row in rows:
        trial = native[row["seed"]]
        if (
            not 0 <= row["seed"] < SPLIT_SIZE or row["seed"] != row["source_seed"]
            or row["staged_cubes"] != 3 or trial["held_admission"] != "admitted"
            or trial["held_cube"] != row["held_cube"]
            or not any(
                branch["admission"] == "accepted" and branch["episode_index"] == row["episode_index"]
                and branch["desired_slot"] == row["desired_slot"]
                for branch in trial["branches"]
            )
        ):
            raise ValueError(f"Invalid train held source receipt at {row['seed']}")
    return data, native


class _HeldRollout(_MacroRollout):
    def __init__(self, sim, row, config, protected):
        super().__init__(
            sim, row["seed"], row["group"], LIMIT, config.use_joint_history, "stage3_held_context",
            config.use_motion_history, spatial=True, recover_gripper=True, recover_upward_line=True,
            learned_query_boundaries=config.use_learned_query_boundaries,
        )
        self.score = _PlacementScore(Expert(sim), row["held_cube"], protected)
        self.desired_slot = row["desired_slot"]
        self.first_strict = self.first_disturbed = None
        self.actuators = sha256()

    def _step_success(self, assembly_succeeded):
        super()._step_success(assembly_succeeded)
        if self.score.observe() and self.score.slot == self.desired_slot and self.first_strict is None:
            self.first_strict = self.steps
        if self.score.disturbed and self.first_disturbed is None:
            self.first_disturbed = self.steps
        # Physical outcomes score the arm. They do not decide when to requery or stop.
        return False

    def _send(self, command):
        before = self.steps
        try:
            return super()._send(command)
        finally:
            if self.steps > before:
                self.actuators.update(np.asarray(self.last_command, dtype="<f8").tobytes())


def _trial(
    sim, renderer, row, source, start, model, *, reset,
    first_candidate=None, first_candidate_slot=None, initial_rgb=None,
):
    if first_candidate is not None and (reset or first_candidate_slot not in range(4)):
        raise ValueError("A first-macro splice requires actual Q context and an explicit candidate slot")
    if first_candidate is None and first_candidate_slot is not None:
        raise ValueError("A diagnostic slot cannot be passed to the native Q arm")
    _restore(sim, start)
    held = source["held_receipt"]
    protected = {int(slot): cube for slot, cube in source["protected_staged"].items()}
    cube, slot = row["held_cube"], row["desired_slot"]
    if (
        not np.array_equal(_integration(sim), start.integration)
        or _array_sha(start.integration) != held["integration_sha256"]
        or sim.state.tolist() != held["q_rad"] or not np.array_equal(sim.state, start.joint_history[-1])
        or _array_sha(start.joint_history) != held["joint_history_sha256"]
        or _array_sha(start.motion_prehistory) != held["motion_prehistory_sha256"]
        or sim.data.ctrl[sim.actions].tolist() != held["last_actuator_target"]
        or len(protected) != 3 or slot in protected or cube in protected.values()
        or _held_geometry(sim, Expert(sim), cube) != protected
        or np.flatnonzero(_LiftScore(sim).pad_support(sim) == 3).tolist() != [cube]
    ):
        raise ValueError(f"Exact held snapshot differs at {row['seed']}")
    policy, preprocess = model
    rollout = _HeldRollout(sim, row, policy.config, protected)
    rollout.last_command = sim.data.ctrl[sim.actions].copy()
    rollout.controller.target = rollout.last_command.copy()
    rollout.history.reset(start.joint_history[0])
    for state in start.joint_history[1:]:
        rollout.history.advance(state)
    rollout.motion_history.records[:] = start.motion_prehistory
    policy.reset()
    if first_candidate is not None:
        first_candidate[0].reset()
    first = None
    dry = 0
    while dry < MAX_DRY_QUERIES:
        if first is None and initial_rgb is not None:
            observation = dict(zip(CAMERA_KEYS, initial_rgb, strict=True)) | {
                STATE: sim.state, JOINT_HISTORY: rollout.history.observation(),
                MOTION_HISTORY: rollout.motion_history.observe(),
            }
        else:
            observation = rollout.observe(renderer)
        if first_candidate is not None and DESIRED_STAGING_SLOT in observation:
            raise RuntimeError("The native Q observation unexpectedly contains the diagnostic slot")
        is_first = first is None
        if is_first:
            actual_rgb = _array_sha(np.stack([observation[key] for key in CAMERA_KEYS]))
            if actual_rgb != held["rgb_sha256"] or not np.array_equal(observation[STATE], start.joint_history[-1]):
                raise RuntimeError(f"Exact first-query RGB/q does not match {row['seed']}")
            if reset:
                observation[MOTION_HISTORY] = np.zeros_like(observation[MOTION_HISTORY])
            first = dict(
                rgb_sha256=actual_rgb, q_sha256=_array_sha(observation[STATE]),
                joint_context_sha256=_array_sha(observation[JOINT_HISTORY]),
                motion_context_sha256=_array_sha(observation[MOTION_HISTORY]),
                executed_motion_buffer_sha256=_array_sha(rollout.motion_history.records),
            )
            if first_candidate is None:
                commands = _predict_macros(policy, preprocess, [observation], CADENCE)[0]
            else:
                diagnostic_goal = {DESIRED_STAGING_SLOT: np.asarray(first_candidate_slot, dtype=np.int64)}
                commands = _predict_macros(*first_candidate, [observation | diagnostic_goal], CADENCE)[0]
                first["diagnostic_free_slot"] = first_candidate_slot
            first["proposed_chunk_sha256"] = _array_sha(commands)
            first["executed_row"] = commands[0].tolist()
            commands = commands[:1]
        else:
            commands = _predict_macros(policy, preprocess, [observation], CADENCE)[0]
            if first_candidate is not None and "q_requery" not in first:
                first["q_requery"] = dict(
                    tick=rollout.steps, proposed_chunk_sha256=_array_sha(commands),
                    motion_context_sha256=_array_sha(observation[MOTION_HISTORY]),
                    diagnostic_slot_passed=False,
                )
        before = rollout.steps
        terminal = rollout.run_predictions(commands)
        if is_first and first_candidate is not None:
            first["macro_receipt"] = dict(
                executed_prediction_rows=len(commands), end_tick=rollout.steps,
                controller_rejected=rollout.controller_failures > 0,
                issued_actuators_sha256=rollout.actuators.hexdigest(),
            )
        if terminal is not None:
            if rollout.steps != LIMIT:
                raise RuntimeError("The raw paired trial ended before its fixed budget")
            break
        dry = dry + 1 if rollout.steps == before else 0
    return dict(
        ticks=rollout.steps, queries=rollout.queries, controller_failures=rollout.controller_failures,
        termination="servo_horizon" if rollout.steps == LIMIT else "no_progress_query_limit",
        actuators_sha256=rollout.actuators.hexdigest(), first_query=first,
        first_strict_same_cube_seat_tick=rollout.first_strict, prior_disturbed_tick=rollout.first_disturbed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--q", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output")
    data, native = _inputs(args.manifest)
    for name, expected in Q_FILES.items():
        with (args.q / name).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen Q differs: {name}")
    model = _load_act(str(args.q), args.device)[:2]
    _check_policy(model[0], CADENCE)
    trials = []
    with (
        DiamondSim() as sim,
        mujoco.Renderer(sim.model, sim.image_size, sim.image_size) as renderer,
        torch.inference_mode(),
    ):
        for row in data["episodes"]:
            sim.layout = SimpleNamespace(**{key: row[key] for key in ("domain", "group", "arm_profile")})
            start = _read_start(sim, args.manifest, row)
            source = native[row["seed"]]
            normal = _trial(sim, renderer, row, source, start, model, reset=False)
            masked = _trial(sim, renderer, row, source, start, model, reset=True)
            na, ma = normal["first_query"], masked["first_query"]
            if any(na[key] != ma[key] for key in (
                "rgb_sha256", "q_sha256", "joint_context_sha256", "executed_motion_buffer_sha256",
            )):
                raise RuntimeError(f"Paired observation or actual motion history drift at {row['seed']}")
            trials.append(dict(
                seed=row["seed"], domain=row["domain"], group=row["group"], arm_profile=row["arm_profile"],
                source_snapshot=row["snapshot"],
                masked_history_was_different=na["motion_context_sha256"] != ma["motion_context_sha256"],
                control=normal, masked=masked,
            ))
            print(f"{row['domain']} {row['seed']} exact pair completed", flush=True)
    a = [row["control"]["first_strict_same_cube_seat_tick"] is not None for row in trials]
    b = [row["masked"]["first_strict_same_cube_seat_tick"] is not None for row in trials]
    write_json(args.output, dict(
        split="train", scope="raw_same_state_placement", official_score_eligible=False,
        physical_held_admission_and_scoring_only=True, q_inputs=["RGB", "joint angles", "joint and motion histories"],
        manifest_sha256=MANIFEST_SHA, q_files=Q_FILES, servo_ticks=LIMIT, normal_cadence=CADENCE,
        first_query_motions_executed_per_arm=1, source_requested_scenes=data["requested_scenes"],
        source_held_admissions=data["held_admissions"], source_teacher_branches=data["branch_admissions"],
        pairs=len(trials), control=sum(a), masked=sum(b), gains=sum(y and not x for x, y in zip(a, b, strict=True)),
        losses=sum(x and not y for x, y in zip(a, b, strict=True)), trials=trials,
    ))


if __name__ == "__main__":
    main()
