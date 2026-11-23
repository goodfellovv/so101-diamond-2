"""Sensor-only yaw and slot corrections for the paired held-release diagnostic."""

import json
from functools import partial

import numpy as np
from scipy.spatial.transform import Rotation

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import STAGED_RELEASE_MIN_JAW_RAD, STAGING_CENTERS, decode_motion
from so101_diamond.motion import PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.scene import GOAL_YAW
from so101_diamond.sim import IMAGE_SIZE

_GOAL_FRAMES = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1]).as_matrix()
_MAX_SLOT_DISTANCE_M = 0.020
_MAX_ENDPOINT_SHIFT_M = 0.006
_MIN_UP = 0.90
_MIN_CARRY_HEIGHT_M = 0.055
_MIN_TRANSFER_HEIGHT_M = 0.045
_MAX_Q_SLOT_SCORE = 0.50
_MIN_ALTERNATE_SCORE = 0.75
_MIN_SCORE_GAIN = 0.25


def intended_slot(nominal):
    distances = np.linalg.norm(STAGING_CENTERS - nominal[:2], axis=-1)
    slot = int(distances.argmin())
    return slot if distances[slot] <= _MAX_SLOT_DISTANCE_M else None


def select_slot(scores, q_slot):
    """Return the best alternative only when all three confidence bounds pass."""
    best = max((slot for slot in range(len(scores)) if slot != q_slot), key=scores.__getitem__)
    accept = (
        scores[q_slot] < _MAX_Q_SLOT_SCORE
        and scores[best] >= _MIN_ALTERNATE_SCORE
        and scores[best] - scores[q_slot] >= _MIN_SCORE_GAIN
    )
    return best, best if accept else None


def corrected_pose(position, frame, offset, relative, *, compensate, locked_slot=None):
    nominal = position + frame @ offset
    source = intended_slot(nominal)
    if source is None:
        return None, "outside_staging"
    slot = source if locked_slot is None else locked_slot
    slot_delta = np.r_[STAGING_CENTERS[slot] - STAGING_CENTERS[source], 0.0]
    heading = (_GOAL_FRAMES[slot] @ relative.T)[:2, 0]
    if np.linalg.norm(heading) < 1e-6:
        return None, "vertical_heading"
    jaw = frame[:2, 0]
    yaw = np.arctan2(jaw[0] * heading[1] - jaw[1] * heading[0], jaw @ heading)
    updated_frame = Rotation.from_rotvec([0, 0, yaw]).as_matrix() @ frame
    updated_position = position + slot_delta
    if compensate:
        shift = nominal + slot_delta - (updated_position + updated_frame @ offset)
        norm = np.linalg.norm(shift)
        updated_position = updated_position + shift * min(
            1.0, _MAX_ENDPOINT_SHIFT_M / max(norm, 1e-9)
        )
    final_cube_xy = (updated_position + updated_frame @ offset)[:2]
    if np.linalg.norm(STAGING_CENTERS - final_cube_xy, axis=-1).argmin() != slot:
        return None, "would_change_slot"
    return (updated_position, updated_frame, slot, float(np.rad2deg(yaw))), "applied"


def _load_feasibility(path, staged_path, device):
    from safetensors import safe_open

    from so101_diamond.slot_feasibility import SlotFeasibility

    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        meta = checkpoint.metadata() or {}
        if json.loads(meta.get("carried", "false")) is not True:
            raise ValueError("Expected a slot scorer trained with the RGB carried-pose head")
        needs_staged = json.loads(meta.get("staged", "false"))
        if not isinstance(needs_staged, bool) or needs_staged != (staged_path is not None):
            raise ValueError("The slot scorer metadata and --staged-slots-checkpoint disagree")
        scorer = SlotFeasibility(int(meta["features"]))
        scorer.load_state_dict({name: checkpoint.get_tensor(name) for name in checkpoint.keys()})
    staged = None
    if staged_path is not None:
        from so101_diamond.staged_slots import StagedSlots

        with safe_open(staged_path, framework="pt", device="cpu") as checkpoint:
            if (checkpoint.metadata() or {}).get("model") != "staged_slots":
                raise ValueError("Expected StagedSlots weights")
            staged = StagedSlots()
            staged.load_state_dict(
                {name: checkpoint.get_tensor(name) for name in checkpoint.keys()}
            )
        staged.to(device).eval()
    return scorer.to(device).eval(), staged


def load_adjustment(
    path,
    device,
    *,
    compensate=False,
    feasibility_path=None,
    staged_path=None,
    reroute_only=False,
    trace_staging=False,
    stage_two_height_m=None,
    stage_two_feasibility=0.75,
    inspect_staged_count=False,
):
    from safetensors import safe_open

    from so101_diamond import carried_pose

    if reroute_only and feasibility_path is None:
        raise ValueError("Reroute-only evaluation requires a slot feasibility checkpoint")
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        meta = checkpoint.metadata() or {}
        if meta.get("input") != "rgb+q" or meta.get("orientation") != "cubic24":
            raise ValueError("Expected an RGB+q cubic24 carried-pose checkpoint")
        if int(meta.get("render_size", IMAGE_SIZE)) != IMAGE_SIZE:
            raise ValueError("The pilot requires the native 144-pixel observation size")
        geometry_scorer = json.loads(meta.get("geometry_scorer", "false"))
        options = {"geometry_scorer": True} if geometry_scorer else {}
        model = carried_pose.CarriedPose(rotation_classes=True, **options)
        model.load_state_dict({name: checkpoint.get_tensor(name) for name in checkpoint.keys()})
    model.to(device).eval()
    scorer, staged = None, None
    metadata = {"geometry_scorer": geometry_scorer, "render_size": IMAGE_SIZE}
    if feasibility_path is not None:
        if not geometry_scorer:
            raise ValueError("Slot feasibility requires the geometric 144-pixel carried head")
        scorer, staged = _load_feasibility(feasibility_path, staged_path, device)
        metadata["slot_feasibility"] = {
            "checkpoint": str(feasibility_path),
            "staged_slots_checkpoint": str(staged_path) if staged_path is not None else None,
            "maximum_q_score_exclusive": _MAX_Q_SLOT_SCORE,
            "minimum_alternate_score": _MIN_ALTERNATE_SCORE,
            "minimum_score_gain": _MIN_SCORE_GAIN,
            "minimum_carry_height_m": _MIN_CARRY_HEIGHT_M,
            "minimum_transfer_height_m": _MIN_TRANSFER_HEIGHT_M,
        }
    return partial(
        _new_adjustment,
        model,
        device,
        compensate,
        scorer,
        staged,
        reroute_only=reroute_only,
        trace_staging=trace_staging,
        stage_two_height_m=stage_two_height_m,
        stage_two_feasibility=stage_two_feasibility,
        inspect_staged_count=inspect_staged_count,
    ), metadata


def _new_adjustment(
    model,
    device,
    compensate,
    scorer,
    staged,
    *,
    reroute_only=False,
    trace_staging=False,
    stage_two_height_m=None,
    stage_two_feasibility=0.75,
    inspect_staged_count=False,
):
    import torch

    from so101_diamond.held_orientation import CAMERA_KEYS, STATE
    from so101_diamond.slot_feasibility import feasibility_features

    scored = False
    locked_slot = None

    def observe_jaw(jaw):
        nonlocal scored, locked_slot
        if not reroute_only or jaw < STAGED_RELEASE_MIN_JAW_RAD or not scored:
            return False
        scored = False
        locked_slot = None
        return True

    @torch.inference_mode()
    def adjust(prediction, state, observe, limits, remaining):
        nonlocal scored, locked_slot
        if state[-1] > 0.25:
            observe_jaw(state[-1])
            return prediction, "jaw_open", None
        try:
            motion = decode_motion(prediction[:MOTION_OUTPUT_SIZE], limits, remaining, spatial=True)
        except ValueError:
            return prediction, "invalid_act_motion", None
        if motion.frame[2, 2] < _MIN_UP:
            return prediction, "tool_not_upright", None

        observation = observe()
        views = np.stack([observation[key] for key in CAMERA_KEYS])
        rgb = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(device)
        joints = torch.as_tensor(observation[STATE], device=device)[None]
        pinch, pinch_frame = model.pinch(joints)
        held, offset, classes = model.heads(model.crop(rgb, pinch), joints)
        held_confidence = held.sigmoid().item()
        confidence, selected = classes.float().softmax(-1).max(-1)
        class_confidence = confidence.item()
        trace = {
            "held_confidence": held_confidence if np.isfinite(held_confidence) else None,
            "class_confidence": class_confidence if np.isfinite(class_confidence) else None,
            "orientation_class": selected.item(),
        }
        if not held_confidence >= 0.90:
            return prediction, "held_uncertain", trace
        if not class_confidence >= 0.70:
            return prediction, "orientation_uncertain", trace
        relative = model.orientations[selected]
        if (pinch_frame @ relative)[0, 2, 2].item() < _MIN_UP:
            return prediction, "cube_not_blue_up", trace
        if not torch.isfinite(offset).all():
            return prediction, "invalid_offset", trace
        carried_height = (pinch + (pinch_frame @ offset[..., None]).squeeze(-1))[0, 2].item()
        offset = offset[0].cpu().numpy()
        relative = relative[0].cpu().numpy()
        nominal = motion.position + motion.frame @ offset
        q_slot = intended_slot(nominal)
        if scorer is not None:
            trace.update(
                q_slot=q_slot,
                carried_height_m=carried_height,
                intended_cube_height_m=float(nominal[2]),
            )
        if (
            scorer is not None
            and not scored
            and q_slot is not None
            and carried_height >= _MIN_CARRY_HEIGHT_M
            and nominal[2] >= _MIN_TRANSFER_HEIGHT_M
            and not (isinstance(motion, PoseMove) and motion.gripper >= STAGED_RELEASE_MIN_JAW_RAD)
        ):
            scored = True
            features = feasibility_features(joints, rgb, carried=model, staged=staged)
            probabilities = scorer(features)[0].sigmoid().cpu().numpy()
            if not np.isfinite(probabilities).all():
                return prediction, "invalid_feasibility_scores", trace
            alternate, locked_slot = select_slot(probabilities, q_slot)
            trace["slot_feasibility"] = {
                "q_slot": q_slot,
                "best_alternate": alternate,
                "locked_slot": locked_slot,
                "probabilities": probabilities.tolist(),
            }
        if reroute_only and locked_slot is None:
            return prediction, "no_alternate_locked", trace
        corrected, reason = corrected_pose(
            motion.position,
            motion.frame,
            offset,
            relative,
            compensate=compensate,
            locked_slot=locked_slot,
        )
        if corrected is None:
            return prediction, reason, trace
        position, frame, slot, yaw_deg = corrected
        result = prediction.copy()
        result[11:17] = frame[:, :2].T.ravel()
        rerouted = q_slot != slot
        if compensate or rerouted:
            result[8:11] = (position - POSITION_ORIGIN_M) / POSITION_SCALE_M
        if scorer is not None:
            trace.update(locked_slot=locked_slot, rerouted=rerouted)
        if trace_staging and staged is not None and rerouted:
            trace["staged_probabilities"] = staged(rgb, joints).softmax(-1)[0, :, 2].tolist()
        return (
            result,
            reason,
            {
                **trace,
                "slot": slot,
                "yaw_delta_deg": yaw_deg,
                "endpoint_shift_mm": float(1000 * np.linalg.norm(position - motion.position)),
            },
        )

    adjust.observe_jaw = observe_jaw
    if stage_two_height_m is not None:
        adjust.stage_two_target = partial(
            _stage_two_target,
            model,
            scorer,
            staged,
            device,
            minimum_height_m=stage_two_height_m,
            minimum_feasibility=stage_two_feasibility,
        )
    if inspect_staged_count:

        @torch.inference_mode()
        def staged_probabilities(observation):
            views = np.stack([observation[key] for key in CAMERA_KEYS])
            rgb = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(device)
            joints = torch.as_tensor(observation[STATE], device=device)[None]
            return staged(rgb, joints).softmax(-1)[0, :, 2].cpu().numpy()

        adjust.staged_probabilities = staged_probabilities
    return adjust


def _stage_two_target(
    model,
    scorer,
    staged,
    device,
    observation,
    *,
    minimum_height_m,
    minimum_feasibility,
    staged_counts=(2,),
    stage_three_unique_empty=False,
    rank_eligible_slots=False,
):
    """Select a confident empty feasible slot without using a Q proposal."""
    import torch

    from so101_diamond.held_orientation import CAMERA_KEYS, STATE
    from so101_diamond.slot_feasibility import feasibility_features

    jaw = float(observation[STATE][-1])
    evidence = {"jaw_rad": jaw}
    if not jaw <= 0.25:
        return evidence | {"status": "jaw_open"}
    views = np.stack([observation[key] for key in CAMERA_KEYS])
    rgb = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(device)
    joints = torch.as_tensor(observation[STATE], device=device)[None]
    occupancy = staged(rgb, joints).softmax(-1)[0]
    if not torch.isfinite(occupancy).all():
        return evidence | {"status": "nonfinite_staging"}
    stable = occupancy[:, 2] >= 0.75
    staged_count = int(stable.sum())
    if staged_count not in staged_counts or not (occupancy[~stable, 2] <= 0.25).all():
        return evidence | {"status": "staging_uncertain"}
    evidence.update(
        staged_probabilities=occupancy[:, 2].tolist(), empty_probabilities=occupancy[:, 0].tolist()
    )
    pinch, frame = model.pinch(joints)
    held, offset, logits = model.heads(model.crop(rgb, pinch), joints)
    if not (
        torch.isfinite(held).all() and torch.isfinite(offset).all() and torch.isfinite(logits).all()
    ):
        return evidence | {"status": "nonfinite_carried"}
    dots = (model.orientations[:, :, 2] * frame[0, 2]).sum(-1)
    blue_up = torch.where(dots >= _MIN_UP, logits[0].float().softmax(-1), 0).sum().item()
    height = (pinch + (frame @ offset[..., None]).squeeze(-1))[0, 2].item()
    held = held.sigmoid().item()
    evidence.update(held_probability=held, blue_up_posterior=blue_up, carried_height_m=height)
    if held < 0.90:
        return evidence | {"status": "held_uncertain"}
    if blue_up < 0.70:
        return evidence | {"status": "blue_up_uncertain"}
    if height < minimum_height_m:
        return evidence | {"status": "carry_low"}
    empty = ~stable & (occupancy[:, 0] >= 0.75)
    if not empty.any():
        return evidence | {"status": "no_vacant_slot"}
    feasibility = scorer(feasibility_features(joints, rgb, carried=model, staged=staged))[
        0
    ].sigmoid()
    rejection = "nonfinite_feasibility"
    if torch.isfinite(feasibility).all():
        evidence["feasibility_probabilities"] = feasibility.tolist()
        candidate = feasibility.masked_fill(~empty, -torch.inf)
        goal = candidate.argmax().item()
        if candidate[goal].item() >= minimum_feasibility:
            if rank_eligible_slots:
                candidates = sorted(
                    enumerate(candidate.tolist()), key=lambda item: (-item[1], item[0])
                )
                evidence["eligible_slots"] = [
                    slot for slot, score in candidates if score >= minimum_feasibility
                ]
            return evidence | {"status": "eligible", "goal_slot": goal}
        rejection = "feasibility_low"
    if stage_three_unique_empty and staged_count == 3 and int(empty.sum()) == 1:
        return evidence | {
            "status": "eligible",
            "goal_slot": int(torch.nonzero(empty).item()),
            "goal_selection": "stage_three_unique_empty",
            "feasibility_status": rejection,
        }
    return evidence | {"status": rejection}
