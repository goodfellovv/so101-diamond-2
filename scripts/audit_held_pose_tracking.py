"""Compare dense held-cube association on ordered, recorded RGB and joint observations."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from so101_diamond.cube_labels import CUBE_POSE, POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.held_pose_tracking import RELEASE_JAW_RAD, HeldCenterTrack, held_mask, held_peak
from so101_diamond.joint_history import _read_dataset
from so101_diamond.scene import CUBE_COUNT


def query_indices(root, episode, cadence, query_index, episode_limit):
    if query_index is None:
        with np.load(root / "macros.npz", allow_pickle=False) as macros:
            index = macros["start"]
            motion_episode = macros["episode_index"]
    else:
        index = np.load(query_index, allow_pickle=False)
    if (
        index.ndim != 1
        or index.dtype.kind not in "iu"
        or not len(index)
        or index[0] < 0
        or index[-1] >= len(episode)
        or np.any(index[1:] <= index[:-1])
    ):
        raise ValueError(f"Observation indices must be strictly increasing within {root}")
    if query_index is None:
        episode_ids = episode[index]
        starts = np.flatnonzero(np.r_[True, episode_ids[1:] != episode_ids[:-1]])
        expected = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
        if not np.array_equal(motion_episode, episode_ids) or not np.array_equal(
            index[starts], expected
        ):
            raise ValueError(f"Motion boundaries do not align with recorded episodes in {root}")
        sequence = np.arange(len(index))
        boundaries = np.maximum.accumulate(np.where(np.isin(sequence, starts), sequence, 0))
        index = index[(sequence - boundaries) % cadence == 0]
    return index if episode_limit is None else index[episode[index] < episode_limit]


def centers(values):
    return values[..., :3] * POSITION_SCALE_M + POSITION_ORIGIN_M


def closest_mm(values, target):
    return float(1000 * np.linalg.norm(values - target, axis=-1).min())


def p90(values):
    return float(np.quantile(values, 0.90)) if values else None


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class Audit:
    def __init__(self, args):
        self.coverage_mm = args.coverage_mm
        self.minimum_logit = args.minimum_logit
        self.track = HeldCenterTrack(max_age=args.max_age, minimum_logit=args.minimum_logit)
        self.counts = Counter()
        self.errors = {name: [] for name in ("lattice", "raw_refined", "raw_hand", "designated_xy")}
        self.outcomes = {
            name: Counter() for name in ("native", "single_held_peak", "hand_only", "tracked")
        }
        self.selected_errors = {name: [] for name in self.outcomes}
        self.wrong_cases = []
        self.wrong_cases_limit = args.wrong_cases

    def observe(
        self, context, truth, peaks, single_peaks, lattice, hypotheses, logits, pinch, frame,
        jaw, opened, hand_count,
    ):
        if not all(np.isfinite(value).all() for value in (truth, peaks, hypotheses, pinch)):
            raise ValueError(f"Non-finite pose observations at {context}")
        hand = hypotheses[-hand_count:]
        hand_logits = logits[-hand_count:]
        choice = self.track.update(
            peaks, hand, hand_logits, pinch, frame,
            tick=context["frame"], jaw=jaw, jaw_opened=opened,
        )
        possible = np.flatnonzero(held_mask(truth, pinch))
        self.counts["observations"] += 1
        if len(possible) > 1:
            self.counts["ambiguous_truth"] += 1
            return
        target = truth[possible[0]] if len(possible) else None
        observed_mode = "held" if target is not None else "non_held"
        self.counts[observed_mode] += 1
        eligible = held_mask(peaks, pinch)
        count = int(eligible.sum())
        self.counts[f"{observed_mode}_native_{count}_eligible_peaks"] += 1
        distance = np.sort(np.linalg.norm(peaks[eligible] - pinch, axis=1))
        rival_gap = float(1000 * (distance[1] - distance[0])) if count > 1 else None
        native = None if choice.native is None else peaks[choice.native]
        single = held_peak(single_peaks, pinch)
        tracked = native if choice.hand is None else hand[choice.hand]
        hand_only = native
        if native is None and jaw < RELEASE_JAW_RAD:
            available = held_mask(hand, pinch) & np.isfinite(hand_logits)
            available &= hand_logits >= self.minimum_logit
            if available.any():
                hand_only = hand[np.where(available, hand_logits, -np.inf).argmax()]

        predictions = {
            "native": native,
            "single_held_peak": None if single is None else single_peaks[single],
            "hand_only": hand_only,
            "tracked": tracked,
        }
        outcomes = {}
        for name, predicted in predictions.items():
            outcome = self.classify(predicted, target)
            self.outcomes[name][outcome] += 1
            outcomes[name] = outcome
            if target is not None and predicted is not None:
                self.selected_errors[name].append(float(1000 * np.linalg.norm(predicted - target)))
        if choice.hand is not None:
            self.counts["track_promotions"] += 1
            self.counts[f"track_promoted_{outcomes['tracked']}"] += 1
        if target is None:
            if any(value == "false_positive" for value in outcomes.values()):
                self.record_wrong_case(context | {
                    "truth": "non_held",
                    "outcomes": outcomes,
                    "native_eligible_peaks": count,
                    "nearest_rival_gap_mm": rival_gap,
                })
            return

        nearest_lattice = closest_mm(lattice, target)
        nearest_refined = closest_mm(hypotheses, target)
        nearest_hand = closest_mm(hand, target)
        error = np.linalg.norm(hypotheses - target, axis=1) * 1000
        plausible = (error <= self.coverage_mm) & np.isfinite(logits)
        best_logit = float(logits[plausible].max()) if plausible.any() else None
        rank = None if best_logit is None else int(1 + np.count_nonzero(logits > best_logit))
        row, col = linear_sum_assignment(((truth[:, None] - peaks[None]) ** 2).sum(-1))
        matched = col[row == possible[0]][0]
        designated = float(1000 * np.linalg.norm(truth[possible[0], :2] - peaks[matched, :2]))
        matched_eligible = bool(eligible[matched])
        matched_selected = choice.native == matched
        self.counts["native_designated_eligible"] += matched_eligible
        self.counts["native_designated_selected"] += bool(matched_selected)
        self.counts["native_designated_lost_to_rival"] += bool(
            matched_eligible and not matched_selected
        )
        for name, value in zip(
            self.errors, (nearest_lattice, nearest_refined, nearest_hand, designated), strict=True
        ):
            self.errors[name].append(value)
        self.counts["raw_refined_covered"] += nearest_refined <= self.coverage_mm
        self.counts["raw_hand_covered"] += nearest_hand <= self.coverage_mm
        top_four_covered = closest_mm(peaks, target) <= self.coverage_mm
        matched_error = float(1000 * np.linalg.norm(peaks[matched] - target))
        self.counts["top_four_covered"] += top_four_covered
        self.counts["top_four_covered_but_designated_outside"] += (
            top_four_covered and matched_error > self.coverage_mm
        )
        good_native = outcomes["native"] == "true_positive"
        good_single = outcomes["single_held_peak"] == "true_positive"
        self.counts["suppression_gained_correct_association"] += good_single and not good_native
        self.counts["suppression_lost_correct_association"] += good_native and not good_single
        if not good_native:
            self.counts["native_misses_with_track"] += choice.track_available
            self.counts["native_misses_with_raw_hand"] += nearest_hand <= self.coverage_mm
            self.counts["native_misses_recovered"] += outcomes["tracked"] == "true_positive"
        if not good_native or not matched_selected:
            self.record_wrong_case({
                **context,
                "truth": "held",
                "outcomes": outcomes,
                "raw_hand_mm": nearest_hand,
                "raw_best_covered_logit": best_logit,
                "raw_best_covered_rank": rank,
                "designated_xy_mm": designated,
                "native_eligible_peaks": count,
                "native_designated_eligible": matched_eligible,
                "native_designated_selected": bool(matched_selected),
                "nearest_rival_gap_mm": rival_gap,
                "track_available": choice.track_available,
            })

    def record_wrong_case(self, item):
        if len(self.wrong_cases) < self.wrong_cases_limit:
            self.wrong_cases.append(item)

    def classify(self, prediction, truth):
        if truth is None:
            return "true_negative" if prediction is None else "false_positive"
        if prediction is None:
            return "false_negative"
        return (
            "true_positive"
            if 1000 * np.linalg.norm(prediction - truth) <= self.coverage_mm
            else "wrong_association"
        )

    def report(self):
        comparison = {}
        for name, counts in self.outcomes.items():
            tp, tn, fp, fn, wrong = (
                counts[key] for key in (
                    "true_positive", "true_negative", "false_positive", "false_negative",
                    "wrong_association",
                )
            )
            comparison[name] = dict(
                counts, precision=ratio(tp, tp + fp + wrong), recall=ratio(tp, tp + fn + wrong),
                non_held_precision=ratio(tn, tn + fn), non_held_recall=ratio(tn, tn + fp),
                non_held_false_positive_rate=ratio(fp, fp + tn),
                selected_held_error_p90_mm=p90(self.selected_errors[name]),
            )
        return {
            "counts": dict(self.counts),
            "p90_mm": {name: p90(values) for name, values in self.errors.items()},
            "comparison": comparison,
            "wrong_cases": self.wrong_cases,
        }


def audit_dataset(root, audit, policy, preprocess, args):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import OBS_STATE

    from so101_diamond.dense_pose import _held_region

    joints, episodes = _read_dataset(root)
    indices = query_indices(
        root, episodes, args.motions_per_query, args.query_index, args.episode_limit
    )
    if not len(indices):
        raise ValueError(f"No requested observations in {root}")
    dataset = LeRobotDataset("local/held-pose-audit", root=root, return_uint8=True)
    previous = None
    hand_count = len(policy.pose_encoder.hand)
    with torch.inference_mode():
        for first in range(0, len(indices), args.batch_size):
            selected = indices[first : first + args.batch_size]
            rows = [dataset[int(index)] for index in selected]
            inputs = {OBS_STATE: torch.from_numpy(joints[selected])}
            for key in policy.pose_camera_keys:
                pixels = torch.stack([row[key] for row in rows])
                inputs[key] = pixels.float().div_(255) if pixels.dtype == torch.uint8 else pixels
            batch = preprocess(inputs)
            measured = batch[OBS_STATE]
            detector = policy.pose_encoder
            detection = detector._detect([batch[key] for key in policy.pose_camera_keys], measured)
            pinch, frame = detector.pinch(measured)
            normalized = (pinch - detector.position_origin) / POSITION_SCALE_M
            held = _held_region(
                detection.hypotheses[..., :3], normalized[:, None], detector.position_origin[2]
            )
            suppressed = detector._peaks(detection.hypotheses, detection.logits, held=held)
            tensors = (*detection, suppressed, pinch, frame)
            values = [tensor.float().cpu().numpy() for tensor in tensors]

            for row, index, (peaks, lattice, hypotheses, logits, single, tip, basis) in zip(
                rows, selected, zip(*values, strict=True), strict=True
            ):
                if int(row["index"]) != index or not np.array_equal(
                    row[OBS_STATE].numpy(), joints[index]
                ):
                    raise ValueError(f"RGB and joints disagree at dataset frame {index} in {root}")
                opened = False
                if previous is None or episodes[previous] != episodes[index]:
                    audit.track.reset()
                else:
                    opened = bool(np.any(joints[previous + 1 : index + 1, -1] >= RELEASE_JAW_RAD))
                previous = index
                truth = centers(row[CUBE_POSE].numpy().reshape(CUBE_COUNT, POSE_SIZE))
                audit.observe(
                    dict(dataset=str(root), episode=int(episodes[index]), frame=int(index)),
                    truth, centers(peaks), centers(single), centers(lattice), centers(hypotheses),
                    logits, tip, basis, float(joints[index, -1]), opened, hand_count,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("datasets", type=Path, nargs="+", help="raw RGB datasets with macros.npz")
    parser.add_argument(
        "--query-index", type=Path, help="explicit global frame indices for one dataset"
    )
    parser.add_argument(
        "--motions-per-query", type=int, default=1, help="stride at teacher boundaries"
    )
    parser.add_argument("--episode-limit", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--coverage-mm", type=float, default=9.0)
    parser.add_argument("--minimum-logit", type=float, default=0.0)
    parser.add_argument("--max-age", type=int, default=40, help="maximum elapsed servo ticks")
    parser.add_argument("--wrong-cases", type=int, default=30)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.query_index is not None and (len(args.datasets) != 1 or args.motions_per_query != 1):
        parser.error("Use explicit query indices with one dataset and default cadence")
    limits = (args.motions_per_query, args.batch_size, args.coverage_mm, args.max_age)
    if (
        any(not np.isfinite(value) or value <= 0 for value in limits)
        or args.wrong_cases < 0
        or not np.isfinite(args.minimum_logit)
        or (args.episode_limit is not None and args.episode_limit < 1)
    ):
        parser.error("Require finite thresholds and positive query, batch, episode and age limits")

    from lerobot.configs import NormalizationMode

    from so101_diamond.learning import _load_act

    policy, preprocess, _ = _load_act(args.checkpoint, args.device)
    if (
        policy.config.pose_encoder != "dense"
        or policy.config.normalization_mapping.get("STATE") != NormalizationMode.IDENTITY
    ):
        parser.error("The audit requires a dense RGB pose encoder and raw joint angles")
    policy.eval()
    audit = Audit(args)
    for root in args.datasets:
        audit_dataset(root, audit, policy, preprocess, args)
    observation_source = "explicit_query_index" if args.query_index else "teacher_motion_starts"
    report = audit.report() | {
        "checkpoint": args.checkpoint,
        "observation_source": observation_source,
        "held_truth": "unique elevated ground-truth center near measured pinch (geometry proxy)",
        "checkpoint_single_held_peak": bool(policy.pose_encoder.single_held_peak),
        "coverage_mm": args.coverage_mm,
        "minimum_logit": args.minimum_logit,
        "max_age_servo_ticks": args.max_age,
        "innovation_radius_mm": 1000 * audit.track.innovation,
        "seed_radius_mm": 1000 * audit.track.seed_radius,
        "datasets": [str(path) for path in args.datasets],
        "motions_per_query": args.motions_per_query,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
