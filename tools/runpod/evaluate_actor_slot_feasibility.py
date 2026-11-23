"""Compare two frozen slot rankers on disjoint, exact actor validation outcomes."""

import argparse
import json
from pathlib import Path

import torch
from train_actor_slot_feasibility import (
    CUTOFFS,
    MIN_EMPTY,
    _actor_rows,
    _load_ranker,
    _report,
    _scores,
)
from train_slot_feasibility import load_carried, load_staged


def _verify_fitted(path, validation_seeds, actor):
    data = json.loads(path.with_suffix(".json").read_text())
    if (
        data.get("split") != "train"
        or data.get("objective") != "actor_specific_slot_feasibility"
        or data.get("outcomes_actor") != actor
    ):
        raise ValueError("Expected the actor-specific ranker's matching training report")
    train_seeds = {row["seed"] for row in data["rows"]}
    if not train_seeds or train_seeds.intersection(validation_seeds):
        raise ValueError("The fitted ranker must use disjoint source seeds")
    return len(train_seeds)


def _paired(status, incumbent, candidate):
    def hits(selection):
        picked = status.gather(1, selection.clamp_min(0)[:, None]).squeeze(1)
        return (selection >= 0) & (picked == 1)

    stage2 = (status == -1).sum(1) == 2
    groups = {"all": torch.ones_like(stage2), "stage2": stage2}
    paired = {}
    for rule in incumbent:
        before, after = hits(incumbent[rule]), hits(candidate[rule])
        paired[rule] = {
            subset: {
                "gains": int((~before & after & mask).sum()),
                "losses": int((before & ~after & mask).sum()),
            }
            for subset, mask in groups.items()
            if mask.any()
        }
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="new paired JSON report")
    parser.add_argument("validation", type=Path, help="actor validation NPZ and matching JSON")
    parser.add_argument("fitted", type=Path, help="actor-trained ranker and its training JSON")
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--carried", type=Path, required=True)
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused JSON report path")
    carried = load_carried(args.carried, args.device)
    if carried.geometry is None:
        parser.error("Use the frozen projected geometry carried model")
    staged = load_staged(args.staged, args.device)
    x, status, empty, seeds, domains, manifest = _actor_rows(
        args.validation, "validation", args.device, carried, staged
    )
    if len(set(seeds)) != len(seeds):
        raise ValueError("Expected one row per independent validation seed")
    train_count = _verify_fitted(args.fitted, seeds, manifest["actor"])
    models = {"incumbent": args.incumbent, "fitted": args.fitted}
    scores = {
        name: _scores(_load_ranker(path, x.shape[-1], args.device), x, args.device)
        for name, path in models.items()
    }
    results = {name: _report(values, empty, status, domains) for name, values in scores.items()}
    paired = _paired(status, results["incumbent"][1], results["fitted"][1])
    report = {
        "objective": "actor_specific_slot_ranker_validation",
        "split": "validation",
        "official_score_eligible": False,
        "actor": manifest["actor"],
        "fitted_training_seeds": train_count,
        "validation": str(args.validation.resolve()),
        "checkpoints": {
            key: str(getattr(args, key).resolve())
            for key in ("incumbent", "fitted", "carried", "staged")
        },
        "minimum_empty_probability": MIN_EMPTY,
        "score_cutoffs": CUTOFFS,
        "metrics": {name: result for name, (result, _) in results.items()},
        "paired_fitted_vs_incumbent": paired,
        "rows": [
            {
                "seed": int(seed),
                "domain": domains[i],
                "slot_status": status[i].tolist(),
                "empty_probability": empty[i].tolist(),
                "scores": {name: values[i].tolist() for name, values in scores.items()},
                "choices": {
                    name: {rule: int(choice[i]) for rule, choice in rules.items()}
                    for name, (_, rules) in results.items()
                },
            }
            for i, seed in enumerate(seeds)
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
