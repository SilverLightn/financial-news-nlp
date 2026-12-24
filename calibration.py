"""Financial sentiment confidence: fit on train, calibrate on train-only split."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from main import (LABELS, REVISION, leakage_audit, load_split, train_models)


def calibrated(probabilities, temperature):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return softmax(np.log(np.clip(probabilities, 1e-15, 1.)) / temperature, axis=1)


def fit_temperature(y, p):
    def objective(log_temperature):
        return log_loss(y, calibrated(p, np.exp(log_temperature)), labels=LABELS)
    result = minimize_scalar(objective, bounds=(-3, 3), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimization failed")
    return float(np.exp(result.x))


def expected_calibration_error(y, p, bins=10):
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    error = 0.
    for i in range(bins):
        mask = index == i
        if mask.any():
            error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


def quality(y, p):
    targets = np.eye(len(LABELS))[y]
    return {"n": len(y), "accuracy": float((p.argmax(axis=1) == y).mean()),
            "log_loss": float(log_loss(y, p, labels=LABELS)),
            "brier_multiclass": float(np.square(p - targets).sum(axis=1).mean()),
            "ece_top_label_10_bins": expected_calibration_error(y, p)}


def selectivity(y, p, threshold):
    keep = p.max(axis=1) >= threshold
    return {"count": int(keep.sum()), "coverage": float(keep.mean()),
            "accuracy_accepted": float((p[keep].argmax(axis=1) == y[keep]).mean())
            if keep.any() else np.nan}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/calibration"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    full_train, train_sha = load_split(args.data, "sent_train.csv")
    valid, valid_sha = load_split(args.data, "sent_valid.csv")
    with threadpool_limits(limits=1):
        unique, outer_slices, outer_audit = leakage_audit(full_train, valid)
        fit, cal = train_test_split(unique, test_size=.2, stratify=unique.label,
                                    random_state=42)
        fit, inner_slices, inner_audit = leakage_audit(fit, cal)
        cal = cal.iloc[np.flatnonzero(inner_slices["deduplicated"])]
        model = train_models(fit)["word_and_char"]
        ycal = cal.label.to_numpy()
        pcal = model.predict_proba(cal.normalized)
        temperature = fit_temperature(ycal, pcal)
        pvalid = model.predict_proba(valid.normalized)
    rows, selected = [], []
    for name, mask in outer_slices.items():
        y = valid.label.to_numpy()[mask]
        for kind, t in [("raw", 1.), ("temperature_scaled", temperature)]:
            p = calibrated(pvalid[mask], t)
            pc = calibrated(pcal, t)
            rows.append({"slice": name, "method": kind, **quality(y, p)})
            # Fix thresholds using calibration confidence, never validation labels.
            for target in (1., .9, .75, .5):
                threshold = float(np.quantile(pc.max(axis=1), 1 - target)) if target < 1 else 0.
                selected.append({"slice": name, "method": kind,
                                 "target_calibration_coverage": target,
                                 "confidence_threshold": threshold,
                                 **selectivity(y, p, threshold)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.output / "metrics.csv", index=False, float_format="%.8f")
    pd.DataFrame(selected).to_csv(args.output / "selectivity.csv", index=False, float_format="%.8f")
    meta = {"dataset_revision": REVISION, "train_sha256": train_sha, "validation_sha256": valid_sha,
            "fit_count": len(fit), "calibration_count": len(cal), "temperature": temperature,
            "outer_audit": outer_audit, "inner_audit": inner_audit,
            "fit_seed": 42, "calibration_fraction": .2,
            "note": "The original official validation split is not used to fit temperature or thresholds."}
    (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(metrics.to_string(index=False))
    print(pd.DataFrame(selected).query("slice == 'deduplicated'").to_string(index=False))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
