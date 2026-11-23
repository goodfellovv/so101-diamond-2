"""Fit and cross-check slot ranking for one fixed held-placement actor."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from train_slot_feasibility import fit_scorer, load_carried, load_data, load_staged

from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.learning import seeds as split_seeds
from so101_diamond.sim import PLACEMENT_DOMAINS
from so101_diamond.slot_feasibility import SlotFeasibility

FOLDS = 5
FOLD_SEED = 2026
MIN_EMPTY = 0.75
CUTOFFS = (0.55, 0.65, 0.75)


def _actor_rows(path, split, device, carried, staged):
    manifest = json.loads(path.with_suffix(".json").read_text())
    if (
        manifest.get("objective") != "actor_specific_held_slot_outcomes"
        or manifest.get("split") != split
    ):
        raise ValueError(f"Expected the actor collection's {split} manifest")
    x, status, seeds, native, _ = load_data(
        path, split, device, carried, staged, act_path=False, require_positive=False
    )
    with np.load(path, allow_pickle=False) as data:
        domains = data["domain"]
        observed = data["slot_observed"]
    expected_seeds = split_seeds(split, 0, SPLIT_SIZE)
    identities = [
        (row["fixture"]["domain"], row["fixture"]["seed"]) for row in manifest["episodes"]
    ]
    if (
        not native
        or domains.shape != seeds.shape
        or not np.isin(domains, PLACEMENT_DOMAINS).all()
        or ((seeds < expected_seeds.start) | (seeds >= expected_seeds.stop)).any()
        or observed.dtype != np.bool_
        or not np.array_equal(observed, status.numpy() >= 0)
        or not observed.any(axis=1).all()
        or list(zip(domains.tolist(), seeds.tolist(), strict=True)) != identities
    ):
        raise ValueError(f"Actor rows require aligned {split} seeds, domains and vacancy masks")
    # The non-path feature layout ends in local empty/present/staged probabilities.
    occupancy = x[..., -3:]
    if (
        not torch.isfinite(x).all()
        or torch.any((occupancy < 0) | (occupancy > 1))
        or not torch.allclose(occupancy.sum(-1), torch.ones_like(occupancy[..., 0]))
    ):
        raise ValueError("Expected frozen staged-slot probabilities in the scorer features")
    order = np.argsort(seeds, kind="stable")
    return x[order], status[order], occupancy[order, :, 0], seeds[order], domains[order], manifest


def _fit_oof(x, status, seeds, device, epochs):
    distinct = np.unique(seeds)
    if len(distinct) < FOLDS:
        raise ValueError(f"At least {FOLDS} distinct train seeds are required")
    held_groups = np.array_split(np.random.default_rng(FOLD_SEED).permutation(distinct), FOLDS)
    scores = torch.empty_like(status, dtype=torch.float32)
    fold_ids = np.zeros(len(seeds), dtype=np.int8)
    losses = []
    truth = (status == 1).float()
    for fold, held_seeds in enumerate(held_groups, start=1):
        held = np.isin(seeds, held_seeds)
        model, curve = fit_scorer(
            x[~held], truth[~held], torch.ones(int((~held).sum())), device, epochs, progress=False
        )
        scores[held] = _scores(model, x[held], device)
        fold_ids[held] = fold
        losses.append({"fold": fold, "held_seeds": sorted(held_seeds.tolist()), "loss": curve})
        print(f"Fold {fold}/{FOLDS} scored {int(held.sum())} held actor rows", flush=True)
    return scores, fold_ids, losses


@torch.inference_mode()
def _scores(model, x, device):
    values = model.eval()(x.to(device)).sigmoid().cpu()
    if not torch.isfinite(values).all():
        raise ValueError("The ranker produced nonfinite scores")
    return values


def _load_ranker(path, width, device):
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        meta = checkpoint.metadata() or {}
        if (
            meta.get("features") != str(width)
            or meta.get("carried") != "true"
            or meta.get("staged") != "true"
            or meta.get("act_path", "false") != "false"
        ):
            raise ValueError("Slot checkpoint must use the same non-path sensor features")
        model = SlotFeasibility(width)
        model.load_state_dict({key: checkpoint.get_tensor(key) for key in checkpoint.keys()})
    return model.to(device).eval()


def _choose(scores, allowed, threshold):
    best, slot = scores.masked_fill(~allowed, -torch.inf).max(-1)
    return torch.where(best >= threshold, slot, -1)


def _summary(selection, status):
    selected = selection >= 0
    outcome = status.gather(1, selection.clamp_min(0)[:, None]).squeeze(1)
    coverage = int(selected.sum())
    correct = int((selected & (outcome == 1)).sum())
    return {
        "selected": coverage,
        "coverage": coverage / len(status),
        "correct": correct,
        "success_per_fixture": correct / len(status),
        "success_given_selection": correct / coverage if coverage else None,
        "failed_vacant": int((selected & (outcome == 0)).sum()),
        "occupied": int((selected & (outcome == -1)).sum()),
    }


def _report(scores, empty, status, domains):
    occupied = (status == -1).sum(1)
    masks = {"all": torch.ones(len(status), dtype=torch.bool)}
    masks.update({f"stage{n}": occupied == n for n in range(status.shape[1])})
    masks.update(
        {
            f"stage2/{domain}": (occupied == 2) & torch.from_numpy(domains == domain)
            for domain in PLACEMENT_DOMAINS
        }
    )
    inferred = empty >= MIN_EMPTY
    choices = {
        "physical_vacancy_diagnostic": _choose(scores, status >= 0, 0),
        **{f"score_{cutoff:.2f}": _choose(scores, inferred, cutoff) for cutoff in CUTOFFS},
    }
    report = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        branch = status[mask]
        report[name] = {
            "fixtures": len(branch),
            "with_correct_slot": int((branch == 1).any(1).sum()),
            "physical_vacancy_diagnostic": _summary(
                choices["physical_vacancy_diagnostic"][mask], branch
            ),
            "runtime_inferred_empty": {
                "fixtures_with_inferred_empty": int(inferred[mask].any(1).sum()),
                **{
                    f"{cutoff:.2f}": _summary(choices[f"score_{cutoff:.2f}"][mask], branch)
                    for cutoff in CUTOFFS
                },
            },
        }
    return report, choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new runtime .safetensors file")
    parser.add_argument("train", type=Path, help="actor outcomes NPZ and matching JSON")
    parser.add_argument("--carried", type=Path, required=True)
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    report_path = args.output.with_suffix(".json")
    if (
        args.epochs < 1
        or args.output.suffix != ".safetensors"
        or (args.output.exists() or report_path.exists())
    ):
        parser.error("Choose positive epochs and a new .safetensors output")
    carried = load_carried(args.carried, args.device)
    if carried.geometry is None:
        parser.error("Use the frozen projected geometry carried model")
    staged = load_staged(args.staged, args.device)
    x, status, empty, seeds, domains, manifest = _actor_rows(
        args.train, "train", args.device, carried, staged
    )
    oof, fold_ids, losses = _fit_oof(x, status, seeds, args.device, args.epochs)
    model, final_loss = fit_scorer(
        x, (status == 1).float(), torch.ones(len(x)), args.device, args.epochs
    )
    scores = {"actor_oof": oof, "final_fit_in_sample": _scores(model, x, args.device)}
    if args.incumbent:
        incumbent = _load_ranker(args.incumbent, x.shape[-1], args.device)
        scores["incumbent_frozen"] = _scores(incumbent, x, args.device)
    results = {name: _report(values, empty, status, domains) for name, values in scores.items()}
    report = {
        "objective": "actor_specific_slot_feasibility",
        "split": "train",
        "official_score_eligible": False,
        "outcomes_actor": manifest["actor"],
        "inputs": {
            key: str(getattr(args, key).resolve()) if getattr(args, key) else None
            for key in ("train", "carried", "staged", "incumbent")
        },
        "incumbent_note": "The frozen incumbent may have seen related teacher supervision.",
        "in_sample_note": "Final deployment fit is scored on its own train rows.",
        "fold_seed": FOLD_SEED,
        "epochs": args.epochs,
        "minimum_empty_probability": MIN_EMPTY,
        "folds": losses,
        "final_loss": final_loss,
        "metrics": {name: result for name, (result, _) in results.items()},
        "rows": [
            {
                "seed": int(seeds[i]),
                "domain": domains[i],
                "fold": int(fold_ids[i]),
                "slot_status": status[i].tolist(),
                "empty_probability": empty[i].tolist(),
                "scores": {name: values[i].tolist() for name, values in scores.items()},
                "choices": {
                    name: {rule: int(choice[i]) for rule, choice in rules.items()}
                    for name, (_, rules) in results.items()
                },
            }
            for i in range(len(seeds))
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        model.cpu().state_dict(),
        args.output,
        metadata={
            "features": str(x.shape[-1]),
            "carried": "true",
            "staged": "true",
            "act_path": "false",
        },
    )
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps({name: result.get("stage2") for name, (result, _) in results.items()}, indent=2)
    )


if __name__ == "__main__":
    main()
