"""Score slot observations on exact, restored native first-held and pre-open fixtures."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from probe_mid_dagger import _load_start
from safetensors import safe_open
from safetensors.torch import load_file

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.learning import SPLIT_SIZE, _summary, seeds
from so101_diamond.macro_rollout import _LiftScore
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.scene import CUBE_COUNT, HALF_CUBE
from so101_diamond.sim import IMAGE_SIZE, DiamondSim
from so101_diamond.staged_slots import StagedSlots, slot_metrics, slot_targets

STAGE_THRESHOLD = 0.75
UNSTAGED_MAX = 0.25
HELD_THRESHOLD = 0.90
MAX_HELD_JAW_RAD = 0.25


def trigger_state(
    probabilities, held_probability, jaw_rad, staged_threshold=STAGE_THRESHOLD,
    held_threshold=HELD_THRESHOLD,
):
    scores = np.asarray(probabilities)[:, 2]
    predicted = np.flatnonzero(scores >= staged_threshold).tolist()
    slots_ready = len(predicted) == CUBE_COUNT - 1 and scores.min() <= UNSTAGED_MAX
    hold_ready = held_probability >= held_threshold and jaw_rad <= MAX_HELD_JAW_RAD
    return predicted, bool(slots_ready), bool(hold_ready)


def trigger_metrics(rows, staged_threshold=STAGE_THRESHOLD, held_threshold=HELD_THRESHOLD):
    def rate(numerator, denominator):
        if denominator == 0:
            return {"successes": 0, "episodes": 0, "success_rate": None, "wilson_95": None}
        return _summary(numerator, denominator)

    by_stage = {}
    true_positive = exact_positive = triggered = 0
    for stage in range(CUBE_COUNT):
        cohort = [row for row in rows if row["target"].count(2) == stage]
        slot_gate = hold_gate = accepted = 0
        for row in cohort:
            predicted, slots_ready, hold_ready = trigger_state(
                row["probabilities"], row["held_probability"], row["jaw_rad"],
                staged_threshold, held_threshold,
            )
            slot_gate += slots_ready
            hold_gate += hold_ready
            if slots_ready and hold_ready:
                accepted += 1
                if stage == CUBE_COUNT - 1:
                    true_positive += 1
                    expected = [i for i, label in enumerate(row["target"]) if label == 2]
                    exact_positive += predicted == expected
        triggered += accepted
        by_stage[str(stage)] = {
            "fixtures": len(cohort), "slot_gate_passes": slot_gate, "hold_gate_passes": hold_gate,
            "trigger_rate": rate(accepted, len(cohort)),
        }
    return {
        "stage_probability_min": staged_threshold,
        "remaining_slot_stage_probability_max": UNSTAGED_MAX,
        "held_probability_min": held_threshold,
        "jaw_max_rad": MAX_HELD_JAW_RAD,
        "stage_three_precision": rate(true_positive, triggered),
        "exact_three_slot_mask_precision": rate(exact_positive, triggered),
        "by_true_staged_count": by_stage,
    }


def load_carried(path, device):
    from so101_diamond.carried_pose import CarriedPose

    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        meta = checkpoint.metadata() or {}
        if (
            meta.get("input") != "rgb+q"
            or meta.get("orientation") != "cubic24"
            or int(meta.get("render_size", IMAGE_SIZE)) != IMAGE_SIZE
        ):
            raise ValueError("Expected native-resolution RGB carried-pose weights")
        model = CarriedPose(
            rotation_classes=True, geometry_scorer=json.loads(meta.get("geometry_scorer", "false"))
        )
        model.load_state_dict({key: checkpoint.get_tensor(key) for key in checkpoint.keys()})
    return model.to(device).eval()


@torch.inference_mode()
def evaluate(model, fixtures, device, size, *, carried=None):
    rows, logits, labels = [], [], []
    seen = set()
    with DiamondSim(image_size=size) as sim:
        lift = _LiftScore(sim) if carried is not None else None
        for fixture in fixtures:
            manifest = fixture / "generation.json" if fixture.is_dir() else fixture
            data = json.loads(manifest.read_text())
            if data.get("split") not in ("validation", "test"):
                raise ValueError(f"Expected a held-out native fixture manifest in {manifest}")
            for row in data["episodes"]:
                if row["event"] != "native_held_release" or not 0 <= row["held_cube"] < CUBE_COUNT:
                    raise ValueError(f"Expected a native held state in {manifest}")
                _load_start(
                    sim, manifest, row, staged_counts=range(CUBE_COUNT), held_cube=row["held_cube"]
                )
                if lift is not None:
                    seed = row["seed"]
                    if (
                        type(seed) is not int or seed not in seeds(data["split"], 0, SPLIT_SIZE)
                        or seed in seen
                    ):
                        raise ValueError(f"Duplicate or out-of-split native seed {seed}")
                    seen.add(seed)
                    held = np.flatnonzero(lift.pad_support(sim) == 3).tolist()
                    is_upright = sim.cube_rotations[row["held_cube"]].as_matrix()[2, 2] >= 0.96
                    if held != [row["held_cube"]] or not is_upright:
                        raise ValueError(f"Expected an upright two-pad hold at seed {seed}")
                staged = np.isin(np.arange(CUBE_COUNT), row["occupied_slots"])
                centers = sim.cube_positions
                xy = np.linalg.norm(centers[:, None, :2] - STAGING_CENTERS, axis=-1)
                height = np.abs(centers[:, 2] - HALF_CUBE)
                expected = slot_targets(xy, height, staged)
                obs = sim.observe()
                rgb = np.stack([obs[key] for key in CAMERA_KEYS])
                images = torch.from_numpy(rgb).permute(0, 3, 1, 2).unsqueeze(0).to(device)
                q = torch.from_numpy(obs[STATE]).unsqueeze(0).to(device)
                prediction = model(images, q)[0].cpu()
                logits.append(prediction)
                labels.append(torch.from_numpy(expected))
                result = dict(
                    seed=row["seed"], domain=row["domain"], capture=row.get("capture", "pre-open"),
                    target=expected.tolist(), probabilities=prediction.softmax(-1).tolist(),
                )
                if carried is not None:
                    held_logit, _ = carried(images, q)
                    result.update(held_probability=held_logit.sigmoid().item(),
                                  jaw_rad=float(obs[STATE][-1]), manifest=str(manifest))
                    mask, slots_ready, hold_ready = trigger_state(
                        result["probabilities"], result["held_probability"], result["jaw_rad"]
                    )
                    result.update(predicted_staged_slots=mask, trigger=slots_ready and hold_ready)
                rows.append(result)
    if not rows:
        raise ValueError("No native fixture observations")
    report = {
        "frames": len(rows),
        **slot_metrics(torch.stack(logits), torch.stack(labels)),
        "episodes": rows,
    }
    if carried is not None:
        domains = sorted({row["domain"] for row in rows})
        report.update(
            official_score_eligible=False,
            policy_commands_executed=False,
            stage_three_trigger=trigger_metrics(rows),
            stage_three_trigger_by_domain={
                domain: trigger_metrics([row for row in rows if row["domain"] == domain])
                for domain in domains
            },
            sensitivity=[
                trigger_metrics(rows, staged, held)
                for staged in (0.50, 0.75, 0.90) for held in (0.80, 0.90, 0.95)
            ],
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--carried-checkpoint", type=Path, help="audit the sensor-only stage-three trigger"
    )
    args = parser.parse_args()
    model = StagedSlots().to(args.device).eval()
    model.load_state_dict(load_file(args.checkpoint), strict=True)
    carried = None
    if args.carried_checkpoint is not None:
        carried = load_carried(args.carried_checkpoint, args.device)
    report = evaluate(model, args.fixtures, args.device, IMAGE_SIZE, carried=carried)
    if carried is not None:
        report.update(staged_checkpoint=str(args.checkpoint),
                      carried_checkpoint=str(args.carried_checkpoint))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
