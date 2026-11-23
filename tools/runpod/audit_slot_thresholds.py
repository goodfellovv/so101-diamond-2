"""Select an ACT reroute cutoff from out-of-fold native training examples only."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from train_slot_feasibility import (
    evaluate_reroutes,
    fit_scorer,
    load_carried,
    load_data,
    load_staged,
)

from so101_diamond.learning import SPLIT_SIZE

CUTOFFS = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85)


def audit(expert, native, *, device, epochs, native_weight, folds, seed):
    expert_x, expert_status, expert_seeds, expert_is_native, _ = expert
    native_x, status, seeds, native_is_native, q_slots = native
    if expert_is_native or not native_is_native or q_slots is None:
        raise ValueError("Expected expert-prefix and native ACT path training datasets")
    ids = np.concatenate((expert_seeds, seeds))
    if len(np.unique(ids)) != len(ids) or np.any((ids < 0) | (ids >= SPLIT_SIZE)):
        raise ValueError("Expected distinct seeds entirely within the training split")
    if not 2 <= folds <= len(seeds):
        raise ValueError("Fold count must be between two and the number of native rows")

    # Sorting first makes held seeds independent of source row order.
    permuted = np.random.default_rng(seed).permutation(np.argsort(seeds))
    scores = torch.empty_like(status, dtype=torch.float32)
    fold_ids = np.empty(len(seeds), dtype=int)
    runs = []
    for fold, held in enumerate(np.array_split(permuted, folds), start=1):
        train = np.ones(len(seeds), dtype=bool)
        train[held] = False
        x = torch.cat((expert_x, native_x[train]))
        truth = (torch.cat((expert_status, status[train])) == 1).float()
        weights = torch.cat(
            (torch.ones(len(expert_x)), torch.full((int(train.sum()),), native_weight))
        )
        model, losses = fit_scorer(x, truth, weights, device, epochs, progress=False)
        with torch.no_grad():
            scores[held] = model(native_x[held].to(device)).sigmoid().cpu()
        fold_ids[held] = fold
        runs.append(
            {
                "fold": fold,
                "training_expert_rows": len(expert_seeds),
                "training_native_rows": int(train.sum()),
                "held_native_seeds": sorted(seeds[held].tolist()),
                "final_loss": losses[-1],
            }
        )
        print(f"Fold {fold}/{folds} scored {len(held)} held native rows", flush=True)
    if not torch.isfinite(scores).all():
        raise ValueError("The scorer produced non-finite predictions")

    counts = {
        cutoff: evaluate_reroutes(scores, status, q_slots, cutoff=cutoff) for cutoff in CUTOFFS
    }
    proposal = max(
        (
            cutoff
            for cutoff, result in counts.items()
            if result["losses"] == 0 and result["gains"] > 0
        ),
        key=lambda cutoff: (counts[cutoff]["gains"], cutoff),
        default=None,
    )
    return {
        "basis": "native training out-of-fold verified ACT path outcomes",
        "expert_rows": len(expert_seeds),
        "native_rows": len(seeds),
        "fold_seed": seed,
        "native_weight": native_weight,
        "epochs": epochs,
        "device": device,
        "max_original_score_exclusive": 0.50,
        "minimum_improvement": 0.25,
        "selection": "maximum gains with zero losses, higher cutoff breaks ties",
        "proposed_cutoff": proposal,
        "cutoffs": {f"{cutoff:.2f}": result for cutoff, result in counts.items()},
        "folds": runs,
        "native_oof": [
            {
                "seed": int(seeds[i]),
                "fold": int(fold_ids[i]),
                "q_slot": int(q_slots[i]),
                "score": scores[i].tolist(),
                "status": status[i].tolist(),
            }
            for i in np.argsort(seeds)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("expert", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("--carried", type=Path, required=True)
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--native-weight", type=float, default=4.0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.epochs < 1 or args.folds < 2 or args.seed < 0 or args.report.exists():
        parser.error(
            "Choose positive epochs, at least two folds, a nonnegative seed and a new report"
        )
    if not 1 <= args.native_weight < math.inf:
        parser.error("--native-weight must be finite and at least one")
    carried = load_carried(args.carried, args.device)
    staged = load_staged(args.staged, args.device)
    rows = [
        load_data(path, "train", args.device, carried, staged, act_path=True)
        for path in (args.expert, args.native)
    ]
    result = audit(
        *rows,
        device=args.device,
        epochs=args.epochs,
        native_weight=args.native_weight,
        folds=args.folds,
        seed=args.seed,
    )
    result["inputs"] = {
        name: str(getattr(args, name).resolve())
        for name in ("expert", "native", "carried", "staged")
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as report:
        report.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("cutoffs", "proposed_cutoff")}, indent=2))


if __name__ == "__main__":
    main()
