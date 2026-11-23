"""Fit gain and harm heads from exact paired native/ACT windows."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from scipy.optimize import minimize
from scipy.special import expit

from so101_diamond.counterfactual_selector import (
    FEATURE_NAMES,
    FEATURE_SCHEMA,
    HEADS,
    selector_features,
)

OBJECTIVE = "counterfactual_actor_selector"
FOLDS = 5
SEED = 2026
MARGINS = (0.0, 0.05, 0.10, 0.20)
HARM_WEIGHTS = (1, 2)
FEATURE_FIELDS = (
    "q",
    "q_commands",
    "q_poses",
    "pinch_height_m",
    "rejection_streak",
    "ticks_since_rgb_progress",
)
PROTOCOL_FIELDS = (
    "bundle",
    "observers",
    "query_cadence",
    "prefix_ticks",
    "minimum_activity_ticks",
    "late_at_tick",
    "window_ticks",
)


def _read(path, split):
    report = json.loads(path.read_text())
    if (
        report["objective"] != OBJECTIVE
        or report["window_ticks"] != 320
        or report["candidate_cadence"] != 6
        or not report["episodes"]
    ):
        raise ValueError(f"Expected paired selector windows in {path}")
    manifests, seen, rows = {}, set(), []
    protocol = None
    for pair in report["episodes"]:
        row = pair["fixture"]
        manifest = (path.parent / pair["manifest"]).resolve()
        if manifest not in manifests:
            meta = json.loads(manifest.read_text())
            if meta["objective"] != OBJECTIVE or meta["split"] != split:
                raise ValueError(f"Expected {split} selector windows in {manifest}")
            manifests[manifest] = (
                meta,
                {(case["seed"], case["band"]): case for case in meta["episodes"]},
            )
        meta, originals = manifests[manifest]
        context = {key: meta[key] for key in PROTOCOL_FIELDS}
        if protocol is None:
            protocol = context
        if protocol != context:
            raise ValueError("Stock bundle, observer, and capture settings must match")
        key = row["seed"], row["band"]
        if (
            pair["split"] != split
            or row["band"] not in ("early", "late")
            or key in seen
            or type(row["seed"]) is not int
            or not meta["seed_start"] <= row["seed"] < meta["seed_stop"]
            or originals.get(key) != row
        ):
            raise ValueError(f"Mismatched, duplicate or out-of-split window {key}")
        seen.add(key)
        feature_path = (manifest.parent / row["features"]).resolve()
        if not feature_path.is_relative_to(manifest.parent):
            raise ValueError(f"Features escape their manifest directory at {feature_path}")
        with np.load(feature_path, allow_pickle=False) as inputs:
            x = selector_features(**{name: inputs[name] for name in FEATURE_FIELDS})
        stock, broad = (pair[name]["success"] for name in ("archived_native", "candidate"))
        if (
            type(stock) is not bool
            or type(broad) is not bool
            or pair["gain"] != (broad and not stock)
            or pair["harm"] != (stock and not broad)
        ):
            raise ValueError(f"Inconsistent paired outcomes at {key}")
        rows.append(
            (
                x,
                {
                    "seed": row["seed"],
                    "band": row["band"],
                    "domain": row["domain"],
                    "prefix_steps": row["prefix_steps"],
                    "features": str(feature_path),
                    "manifest": str(manifest),
                    "stock": stock,
                    "broad": broad,
                },
            )
        )
    rows.sort(key=lambda pair: (pair[1]["seed"], pair[1]["band"]))
    x, descriptions = zip(*rows, strict=True)
    return np.stack(x), list(descriptions), protocol, report["candidate"]


def _seed_weights(seeds):
    _, index, counts = np.unique(seeds, return_inverse=True, return_counts=True)
    return 1.0 / counts[index]


def _fit(x, y, seeds, l2):
    weights = _seed_weights(seeds)
    mean = np.average(x, axis=0, weights=weights).astype(np.float32)
    variance = np.average((x - mean) ** 2, axis=0, weights=weights)
    scale = np.where(variance > 1e-12, np.sqrt(variance), 1).astype(np.float32)
    data = ((x - mean) / scale).astype(np.float64)
    mass = weights.sum()
    weights /= mass

    def loss(params, targets):
        coef, bias = params[:-1], params[-1]
        logits = data @ coef + bias
        error = weights * (expit(logits) - targets)
        value = weights @ (np.logaddexp(0, logits) - targets * logits)
        return value + 0.5 * l2 * (coef @ coef), np.r_[data.T @ error + l2 * coef, error.sum()]

    coefficients, biases, diagnostics = [], [], []
    for name, targets in zip(HEADS, y.T, strict=True):
        prevalence = ((weights @ targets) * mass + 0.5) / (mass + 1)
        initial = np.r_[np.zeros(data.shape[1]), np.log(prevalence / (1 - prevalence))]
        constant = bool(np.all(targets == targets[0]))
        params = initial
        if not constant:
            result = minimize(
                loss,
                initial,
                args=(targets,),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 1000},
            )
            if not result.success:
                raise RuntimeError(f"Logistic head {name} failed: {result.message}")
            params = result.x
        coefficients.append(params[:-1])
        biases.append(params[-1])
        diagnostics.append(
            {
                "head": name,
                "positives": int(targets.sum()),
                "constant_fold_prior": constant,
                "penalized_loss": float(loss(params, targets)[0]),
            }
        )
    return {
        "mean": mean,
        "scale": scale,
        "coef": np.asarray(coefficients, dtype=np.float32),
        "bias": np.asarray(biases, dtype=np.float32),
    }, diagnostics


def _predict(model, x):
    return expit(((x - model["mean"]) / model["scale"]) @ model["coef"].T + model["bias"])


def _outcomes(rows):
    stock = np.asarray([row["stock"] for row in rows])
    broad = np.asarray([row["broad"] for row in rows])
    return stock, broad, np.column_stack((~stock & broad, stock & ~broad))


def _oof(x, y, seeds, l2):
    groups = np.array_split(np.random.default_rng(SEED).permutation(np.unique(seeds)), FOLDS)
    scores = np.empty(y.shape, dtype=np.float32)
    assignments = np.empty(len(seeds), dtype=np.int8)
    reports = []
    for fold, held_seeds in enumerate(groups, start=1):
        held = np.isin(seeds, held_seeds)
        model, diagnostics = _fit(x[~held], y[~held], seeds[~held], l2)
        scores[held] = _predict(model, x[held])
        assignments[held] = fold
        reports.append(
            {"fold": fold, "held_seeds": sorted(held_seeds.tolist()), "fit": diagnostics}
        )
    return scores, assignments, reports


def _selection(stock, broad, selected, seeds):
    gain, harm = selected & ~stock & broad, selected & stock & ~broad
    gain_count, harm_count = int(gain.sum()), int(harm.sum())
    weights = _seed_weights(seeds)
    return {
        "selected": int(selected.sum()),
        "selected_seeds": len(np.unique(seeds[selected])),
        "selected_rate": float(selected.mean()),
        "successes": int(np.where(selected, broad, stock).sum()),
        "gains": gain_count,
        "harms": harm_count,
        "net_gains": gain_count - harm_count,
        "seed_weighted_net_gain_rate": float((weights @ gain - weights @ harm) / weights.sum()),
        "selected_both_succeed": int((selected & stock & broad).sum()),
        "selected_both_fail": int((selected & ~stock & ~broad).sum()),
    }


def _metrics(rows, scores=None):
    stock, broad, _ = _outcomes(rows)
    seeds = np.asarray([row["seed"] for row in rows])
    bands = np.asarray([row["band"] for row in rows])
    metrics = {}
    for band in ("all", "early", "late"):
        mask = np.ones(len(rows), dtype=bool) if band == "all" else bands == band
        if not mask.any():
            continue
        a, b, g = stock[mask], broad[mask], seeds[mask]
        current = {
            "windows": len(g),
            "seed_groups": len(np.unique(g)),
            "both_succeed": int((a & b).sum()),
            "both_fail": int((~a & ~b).sum()),
            "always_stock": _selection(a, b, np.zeros(len(g), dtype=bool), g),
            "always_broad": _selection(a, b, np.ones(len(g), dtype=bool), g),
        }
        if scores is not None:
            gain, harm = scores[mask].T
            current["selector"] = {
                f"harm_x{weight}": {
                    f"{margin:.2f}": _selection(a, b, gain - weight * harm > margin, g)
                    for margin in MARGINS
                }
                for weight in HARM_WEIGHTS
            }
        metrics[band] = current
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new selector .safetensors and companion .json")
    parser.add_argument("train", type=Path, help="paired selector train report")
    parser.add_argument(
        "validation", type=Path, help="paired selector independent validation report"
    )
    parser.add_argument("--l2", type=float, default=0.1)
    args = parser.parse_args()
    report_path = args.output.with_suffix(".json")
    if (
        args.output.suffix != ".safetensors"
        or args.output.exists()
        or report_path.exists()
        or not 0 < args.l2 < np.inf
    ):
        parser.error("Choose a new .safetensors output and positive finite L2")
    tx, train, stock_protocol, broad = _read(args.train, "train")
    vx, validation, vprotocol, vbroad = _read(args.validation, "validation")
    train_seeds = np.asarray([row["seed"] for row in train])
    if vprotocol != stock_protocol or vbroad != broad:
        raise ValueError("Train and validation must use the same pair of interventions")
    if set(train_seeds).intersection(row["seed"] for row in validation):
        raise ValueError("Training and validation share original seeds")
    _, _, y = _outcomes(train)
    absent = [name for name, present in zip(HEADS, y.any(0), strict=True) if not present]
    model = None
    report = {
        "objective": "counterfactual_actor_selector_fit",
        "official_score_eligible": False,
        "feature_schema": FEATURE_SCHEMA,
        "feature_names": FEATURE_NAMES,
        "heads": HEADS,
        "interventions": {"stock": stock_protocol, "broad": broad},
        "inputs": {
            "train": str(args.train.resolve()),
            "validation": str(args.validation.resolve()),
        },
        "l2": args.l2,
        "decision": "gain probability minus weighted harm probability strictly exceeds margin",
        "margins": MARGINS,
        "harm_weights": HARM_WEIGHTS,
    }
    if absent or len(np.unique(train_seeds)) < FOLDS:
        report.update(
            status="diagnostic_only",
            absent_train_heads=absent,
            insufficient_seed_groups=len(np.unique(train_seeds)) < FOLDS,
            train_metrics=_metrics(train),
            validation_metrics=_metrics(validation),
            train_rows=train,
            validation_rows=validation,
        )
    else:
        oof, folds, diagnostics = _oof(tx, y, train_seeds, args.l2)
        model, final = _fit(tx, y, train_seeds, args.l2)
        scores = _predict(model, vx)
        report.update(
            status="fitted",
            folds=diagnostics,
            fold_seed=SEED,
            final_fit=final,
            train_oof_metrics=_metrics(train, oof),
            validation_metrics=_metrics(validation, scores),
            train_rows=[
                row | {"fold": int(fold), "probabilities": score.tolist()}
                for row, fold, score in zip(train, folds, oof, strict=True)
            ],
            validation_rows=[
                row | {"probabilities": score.tolist()}
                for row, score in zip(validation, scores, strict=True)
            ],
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if model is not None:
        save_file(
            model,
            args.output,
            metadata={
                "feature_schema": FEATURE_SCHEMA,
                "feature_names": json.dumps(FEATURE_NAMES),
                "heads": json.dumps(HEADS),
            },
        )
    with report_path.open("x") as file:
        file.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps({"status": report["status"], "validation": report["validation_metrics"]["all"]})
    )


if __name__ == "__main__":
    main()
