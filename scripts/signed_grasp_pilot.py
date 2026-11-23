"""Opt-in native Q signed grasp proposal and scoped approach edit."""

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from so101_diamond.cube_labels import POSITION_SCALE_M
from so101_diamond.expert import CLEARANCE, PICK_OFFSET
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.macro_rollout import STAGED_RELEASE_MIN_JAW_RAD, decode_motion
from so101_diamond.motion import CartesianLine, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE, QUERY_BOUNDARY_INDEX
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.signed_grasp import (
    associate,
    candidate_features,
    centers,
    choose_direction,
    direction_class,
)

HIGH_PICK_M = CLEARANCE - 0.020
LOW_PICK_M = 0.040
PICK_RADIUS_M = 0.021
STAGE_INDICATION_M = 0.020
MAX_CLOSED_RAD = 0.24
MIN_UP = 0.96


@dataclass(frozen=True)
class Pick:
    approach: int
    close: int
    descent: int


def _motions(commands, limits, remaining):
    result = []
    for row in commands:
        try:
            result.append(decode_motion(row[:MOTION_OUTPUT_SIZE], limits, remaining, spatial=True))
        except ValueError:
            break
    return result


def _pick(motions, count):
    """Find a complete open approach and closing macro in the executable prefix."""
    for close, motion in enumerate(motions[:count]):
        if not isinstance(motion, PoseMove):
            continue
        if motion.gripper >= STAGED_RELEASE_MIN_JAW_RAD:
            continue
        if close < 2 or motion.gripper > MAX_CLOSED_RAD or motion.position[2] > LOW_PICK_M:
            return None
        descent = close - 1
        if motions[descent].position[2] > LOW_PICK_M:
            return None
        chain = []
        for index in range(close, -1, -1):
            command = motions[index]
            if (
                command.frame[2, 2] < MIN_UP
                or np.linalg.norm(command.position[:2] - motion.position[:2]) > PICK_RADIUS_M
            ):
                break
            chain.append(index)
        for index in reversed(chain):
            command = motions[index]
            if index < descent and isinstance(command, PoseMove) and command.position[2] >= HIGH_PICK_M:
                return Pick(index, close, descent)
        return None
    return None


def _goal_hint(motions, pick):
    """Require consistent high and low near-cell destinations while the planned jaw is closed."""
    placements = []
    for motion in motions[pick.close + 1:]:
        if isinstance(motion, PoseMove) and motion.gripper > MAX_CLOSED_RAD:
            break
        if motion.frame[2, 2] < MIN_UP or motion.position[2] > 0.105:
            continue
        if np.linalg.norm(motion.position[:2] - motions[pick.close].position[:2]) <= 0.040:
            continue
        distances = np.linalg.norm(STAGING_CENTERS - motion.position[:2], axis=1)
        slot = int(distances.argmin())
        if distances[slot] <= STAGE_INDICATION_M:
            placements.append((slot, motion.position[2]))
    slots = {slot for slot, _ in placements}
    heights = [height for _, height in placements]
    if (
        len(slots) == 1 and len(heights) >= 2
        and max(heights) >= 0.050 and max(heights) - min(heights) >= 0.015
    ):
        return next(iter(slots)), slots
    return None, slots


def _rotated_prefix(commands, motions, pick, heading):
    result = commands[:pick.close + 1].copy()
    nominal = motions[pick.descent].frame[:2, 0]
    nominal = nominal / np.linalg.norm(nominal)
    for index in range(pick.approach, pick.close + 1):
        xy = motions[index].frame[:2, 0]
        xy = xy / np.linalg.norm(xy)
        if xy @ nominal < 0.90:
            return None
        c = float(np.clip(xy @ heading, -1, 1))
        s = float(xy[0] * heading[1] - xy[1] * heading[0])
        rotate = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        result[index, 11:17] = (result[index, 11:17].reshape(2, 3) @ rotate.T).ravel()
    return result


def _closed_lift(motions, pick, count, estimate, cube):
    index = pick.close + 1
    if index >= count or index >= len(motions):
        return None
    motion = motions[index]
    if (
        motion.position[2] < HIGH_PICK_M or motion.frame[2, 2] < MIN_UP
        or np.linalg.norm(motion.position[:2] - motions[pick.close].position[:2]) > PICK_RADIUS_M
        or associate(estimate, motion.position[:2]) != cube
        or not (
            isinstance(motion, CartesianLine)
            or isinstance(motion, PoseMove) and motion.gripper <= MAX_CLOSED_RAD
        )
    ):
        return None
    return index


def _compensated_lift(commands, motions, pick, lift, heading, limits, remaining):
    edited = _rotated_prefix(commands, motions, Pick(pick.approach, lift, pick.descent), heading)
    if edited is None:
        return None
    updated = _motions(edited, limits, remaining)
    if len(updated) != len(edited):
        return None
    lower = [
        i for i in range(pick.approach + 1, pick.close + 1)
        if motions[i].position[2] < HIGH_PICK_M
    ]
    offsets = []
    for i in [*lower, lift]:
        delta = -PICK_OFFSET * (updated[i].frame[:2, 0] - motions[i].frame[:2, 0])
        edited[i, 8:10] += delta / POSITION_SCALE_M
        offsets.append(dict(index=i, delta_xy_m=delta.tolist()))
    return edited, offsets


class SignedGraspPilot:
    def __init__(self, mode, head, staged, device, *, profile="close"):
        if staged is None:
            raise ValueError("Signed grasp requires the unchanged native RGB StagedSlots model")
        self.mode, self.head, self.staged, self.device = mode, head, staged, device
        if profile not in ("close", "compensated-lift"):
            raise ValueError(f"Unknown signed-grasp execution profile {profile!r}")
        self.profile = profile

    def _state(self, rollout):
        if not hasattr(rollout, "signed_grasp"):
            rollout.signed_grasp = dict(counts=Counter(), event=None)
        return rollout.signed_grasp

    @torch.inference_mode()
    def apply(self, rollout, observation, chunk, tail, estimate, trace):
        state = self._state(rollout)
        if state["event"] is not None:
            return chunk
        measured = observation[STATE]
        if (
            not np.isfinite(measured).all()
            or min(measured[-1], rollout.last_command[-1]) < STAGED_RELEASE_MIN_JAW_RAD
        ):
            return chunk
        if rollout.recover_joint_target:
            raise ValueError("The signed-grasp pilot requires baseline B1 without joint fallback")
        motions = _motions(tail[0], rollout.sim.limits, rollout.limit - rollout.steps)
        pick = _pick(motions, chunk.shape[1])
        if pick is None:
            state["counts"]["no_complete_pick"] += 1
            return chunk
        if rollout.learned_query_boundaries and np.any(chunk[0, :pick.close, QUERY_BOUNDARY_INDEX] > 0):
            state["counts"]["native_boundary_before_close"] += 1
            return chunk
        cube = associate(estimate, motions[pick.descent].position[:2])
        if cube is None or associate(estimate, motions[pick.close].position[:2]) != cube:
            state["counts"]["ambiguous_pick_target"] += 1
            return chunk
        views = np.stack([observation[key] for key in CAMERA_KEYS])
        rgb = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(self.device)
        q = torch.from_numpy(measured)[None].to(self.device)
        probabilities = self.staged(rgb, q).softmax(-1)[0].cpu().numpy()
        vacant = set(np.flatnonzero(probabilities[:, 0] >= 0.75).tolist())
        occupied = set(np.flatnonzero(probabilities[:, 2] >= 0.75).tolist())
        if (
            len(vacant) not in (1, 2) or len(vacant | occupied) != 4
            or np.any(np.linalg.norm(STAGING_CENTERS - centers(estimate)[cube, :2], axis=1) < 0.020)
        ):
            state["counts"]["unknown_vacancy_or_pick_near_staging"] += 1
            return chunk
        hint, nearby = _goal_hint(motions, pick)
        goal = next(iter(vacant)) if len(vacant) == 1 and nearby <= vacant else hint
        if goal not in vacant:
            state["counts"]["q_goal_ambiguous_or_occupied"] += 1
            return chunk
        feature = candidate_features(estimate[cube], measured, goal)
        if feature is None:
            state["counts"]["not_confident_blue_up"] += 1
            return chunk
        directions, rows = feature
        raw_axis = motions[pick.descent].frame[:2, 0]
        raw_class = direction_class(directions, raw_axis / np.linalg.norm(raw_axis))
        predicted, scores = choose_direction(self.head, rows)
        if predicted is None or raw_class is None or raw_class == predicted:
            state["counts"][
                "uncertain_head" if predicted is None else
                "ambiguous_native_axis" if raw_class is None else "same_axis"
            ] += 1
            return chunk
        extra = {}
        if self.profile == "compensated-lift":
            lift = _closed_lift(motions, pick, chunk.shape[1], estimate, cube)
            if lift is None:
                state["counts"]["no_native_same_target_closed_lift"] += 1
                return chunk
            if rollout.learned_query_boundaries and chunk[0, pick.close, QUERY_BOUNDARY_INDEX] > 0:
                state["counts"]["native_boundary_before_lift"] += 1
                return chunk
            corrected = _compensated_lift(
                chunk[0], motions, pick, lift, directions[predicted],
                rollout.sim.limits, rollout.limit - rollout.steps,
            )
            if corrected is None:
                state["counts"]["incoherent_native_pick_frames"] += 1
                return chunk
            edited, offsets = corrected
            extra = dict(profile=self.profile, lift_macro=lift, offsets=offsets, requested_refresh_after_lift=True)
        else:
            edited = _rotated_prefix(chunk[0], motions, pick, directions[predicted])
        if edited is None:
            state["counts"]["incoherent_native_pick_frames"] += 1
            return chunk
        state["event"] = dict(
            mode=self.mode, tick=rollout.steps, query_index=len(rollout.tape),
            actuators_before=trace["actuators_before"], original_calls=list(trace["calls"]),
            observation=trace["observation"], slot=int(goal), observed_vacancies=sorted(vacant),
            q_slot_hint=hint, native_class=raw_class, predicted_class=predicted,
            scores=scores.tolist(), modified_macros=list(range(pick.approach, len(edited))),
            native_macros=int(chunk.shape[1]), requested_refresh_after_close=not extra,
            **extra,
        )
        state["counts"]["proposed"] += 1
        if self.mode == "shadow":
            return chunk
        return edited[None]

    def record_query(self, rollout, trace):
        event = self._state(rollout)["event"]
        if event is not None and len(rollout.tape) == event["query_index"] + 1:
            event["first_requery"] = {
                key: trace[key] for key in ("tick", "actuators_before", "observation", "selected")
            }

    def report(self, rollout):
        state = self._state(rollout)
        return dict(counts=dict(state["counts"]), event=state["event"])


def verify(off_path, tested_path):
    off = json.loads(off_path.read_bytes())
    tested = json.loads(tested_path.read_bytes())
    mode = tested["signed_grasp"]["mode"]
    keys = (
        "domain", "split", "seed_offset", "motions_per_query", "recover_after_staged_grasp",
        "staged_checkpoint", "late_assembly_checkpoint", "assembly_recovery_checkpoint",
    )
    if any(off.get(key) != tested.get(key) for key in keys) or mode not in ("shadow", "active"):
        raise ValueError("Expected fixed native controls and one signed-grasp experiment")
    by_family = {row["seed"]: row for row in off["episodes"]}
    if len(by_family) != len(off["episodes"]) or not tested["episodes"]:
        raise ValueError("Expected unique native control families and paired trials")
    counts = Counter()
    swaps = []
    coverage = Counter()
    seen = set()
    for row in tested["episodes"]:
        if row["seed"] in seen:
            raise ValueError("Duplicate signed grasp evaluation seed")
        seen.add(row["seed"])
        base = by_family[row["seed"]]
        diagnostic = row["signed_grasp"]
        event = diagnostic["event"]
        old, new = (item["repair_pilot"]["queries"] for item in (base, row))
        if any(base[key] != row[key] for key in ("domain", "group", "arm_profile")):
            raise ValueError(f"Reset conditions differ at seed {row['seed']}")
        counts.update(diagnostic["counts"])
        if mode == "shadow" or event is None:
            if base != {key: value for key, value in row.items() if key != "signed_grasp"}:
                raise ValueError(f"Unchanged native trajectory diverged at seed {row['seed']}")
        if event is not None:
            index = event["query_index"]
            query = old[index]
            reference = {
                key: value for key, value in query.items() if key != "chunk"
            }
            if (
                old[:index] != new[:index]
                or reference != {key: value for key, value in new[index].items() if key != "chunk"}
                or query["selected"] != "q"
                or event["observation"] != query["observation"]
                or event["actuators_before"] != query["actuators_before"]
                or event["original_calls"] != query["calls"]
                or (query["chunk"] != new[index]["chunk"]) != (mode == "active")
            ):
                raise ValueError(f"Signed grasp prefix differs at seed {row['seed']}")
            coverage[f"stage_{4 - len(event['observed_vacancies'])}"] += 1
        if base["success"] != row["success"]:
            swaps.append({"seed": row["seed"], "baseline": base["success"], "tested": row["success"]})
    print(json.dumps(dict(
        mode=mode, domain=tested["domain"], paired=len(tested["episodes"]),
        proposals_by_staged_count=dict(coverage), query_counts=dict(counts),
        gains=sum(row["tested"] for row in swaps), losses=sum(row["baseline"] for row in swaps),
        changes=swaps,
    )))
