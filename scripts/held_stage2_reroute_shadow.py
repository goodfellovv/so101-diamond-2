"""Score a fresh incumbent reroute proposal on an unchanged held stage-two observation."""

from collections import Counter
from functools import partial

import numpy as np
from carried_yaw_pilot import load_adjustment

from so101_diamond.held_orientation import CAMERA_KEYS, STATE

VACANCY_MIN = 0.75


def load_shadow(paths, device):
    carried, scorer, staged_path = (path.resolve() for path in paths)
    factory, metadata = load_adjustment(
        carried,
        device,
        compensate=True,
        feasibility_path=scorer,
        staged_path=staged_path,
        reroute_only=True,
    )
    return partial(_observe, factory, device), {
        "carried_pose_checkpoint": str(carried),
        "minimum_vacancy_probability": VACANCY_MIN,
        "lock_state": "fresh_per_fixture",
        "exposure": "unchanged_first_held_q_query_through_first_stock_scoring_attempt",
        **metadata,
    }


def _observe(factory, device, observation, commands, limits, remaining):
    import torch

    # Load the same StagedSlots module as the incumbent scorer.
    staged = factory.args[-1]
    rgb = np.stack([observation[key] for key in CAMERA_KEYS])
    images = torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].to(device)
    state = observation[STATE]
    joints = torch.from_numpy(state)[None].to(device)
    occupancy = staged(images, joints).softmax(-1)[0].cpu().numpy()
    finite = np.isfinite(occupancy).all()
    vacant = np.flatnonzero(occupancy[:, 0] >= VACANCY_MIN).tolist() if finite else []
    protected = np.flatnonzero(occupancy[:, 2] >= VACANCY_MIN).tolist() if finite else []
    result = {
        "slot_probabilities": occupancy.tolist() if finite else None,
        "inferred_vacancies": vacant,
        "inferred_protected": protected,
        "measured_jaw_rad": float(state[-1]),
        "selected_slot": None,
        "stock_carried": None,
        "stock_score": None,
        "macro_reasons": [],
    }
    adjust = factory()
    for index, command in enumerate(commands):
        # The regular reroute reacquires images while executing. This shadow uses the fixed
        # query frame, discards all proposed controls and stops at the first scoring attempt.
        _, reason, detail = adjust(command.copy(), state, lambda: observation, limits, remaining)
        result["macro_reasons"].append(reason)
        if detail is not None:
            result["stock_carried"] = {
                key: detail[key]
                for key in (
                    "held_confidence",
                    "class_confidence",
                    "orientation_class",
                    "carried_height_m",
                    "intended_cube_height_m",
                )
                if key in detail
            }
        decision = (detail or {}).get("slot_feasibility")
        if decision is not None:
            result["stock_score"] = {"macro_index": index, **decision}
            break
        if reason == "invalid_feasibility_scores":
            break

    topology, decision = len(vacant) == len(protected) == 2, result["stock_score"]
    if not topology:
        result["status"] = "vacancy_unconfirmed"
    elif decision is None:
        result["status"] = "no_stock_score"
    elif (locked := decision["locked_slot"]) is None:
        result["status"] = "no_alternate_lock"
    elif {decision["q_slot"], locked} != set(vacant):
        result["status"] = "stock_pair_disagrees_with_inferred_vacancies"
    else:
        result.update(status="selected_alternate", selected_slot=locked)
    return result


def _success(trial, retained):
    return trial["next_slot_succeeded"] and (
        not retained or trial["prior_staging_retained_to_horizon"]
    )


def summarize_shadow(rows):
    """Compare one frozen observable choice per scene to Q and best of physical branches."""
    statuses, scores = Counter(), {}
    for row in rows:
        shadow = row.get("stage_two_slot_shadow")
        if shadow is None:
            continue
        statuses[shadow["status"]] += 1
        selected = shadow["selected_slot"]
        goal = row["explicit_goals"].get(str(selected))
        unresolved = selected is not None and goal is None
        statuses["unresolved_selected_slot"] += unresolved
        statuses["exact_vacancy_sets"] += set(shadow["inferred_vacancies"]) == {
            int(slot) for slot in row["explicit_goals"]
        }
        for name, retained in (("strict", False), ("strict_and_prior_retained", True)):
            counts = scores.setdefault(name, Counter())
            q = _success(row["q"], retained)
            chosen = q if selected is None else goal is not None and _success(goal, retained)
            either = any(_success(trial, retained) for trial in row["explicit_goals"].values())
            counts.update(
                scenes=1,
                q=q,
                selected_policy_lower_bound=chosen,
                gains=chosen and not q,
                losses_upper_bound=q and not chosen,
                best_of_two=either,
                best_of_two_gains=either and not q,
                best_of_two_losses=q and not either,
            )
    return {"counts": dict(statuses), "outcomes": {key: dict(row) for key, row in scores.items()}}
