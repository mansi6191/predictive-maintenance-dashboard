"""Train the 24-hour failure classifier and evaluate it the way it will be used.

    python -m pdm.train --out models --machines 8 --days 90

Evaluation uses a chronological split with a 24 h embargo (training labels look 24 h
ahead, so rows just before the cut would leak test-period failures) and reports both
row-level metrics and alert-level metrics (failures caught, lead time, false alarms).
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline

from . import __version__
from .alerts import AlertPolicy
from .config import SENSORS, STEP_MINUTES
from .features import FEATURE_NAMES, build_features
from .model import ModelBundle
from .simulator import generate_dataset

log = logging.getLogger("pdm.train")
EMBARGO = pd.Timedelta(hours=24)
ZERO = pd.Timedelta(0)


def make_pipeline(n_estimators: int = 120, seed: int = 0) -> Pipeline:
    return Pipeline(
        [
            # sensor dropouts leave NaNs; median imputation keeps the forest simple
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=12,
                    min_samples_leaf=20,
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )


def evaluate_alerting(
    test: pd.DataFrame, proba: np.ndarray, threshold: float, consecutive: int, margin: float
) -> dict:
    """Replay the test period through the production alert policy."""
    horizon = pd.Timedelta(hours=24)
    failures = detected = fires = false_alerts = 0
    lead_hours: list[float] = []
    for _, g in test.assign(prob=proba).groupby("machine_id"):
        policy = AlertPolicy(threshold, consecutive, margin)
        fire_times = [ts for ts, p in zip(g["timestamp"], g["prob"]) if policy.update(p) == "fire"]
        fail_times = list(g.loc[g["failure_event"], "timestamp"])
        fires += len(fire_times)
        false_alerts += sum(not any(ZERO <= ft - t <= horizon for ft in fail_times) for t in fire_times)
        for ft in fail_times:
            failures += 1
            hits = [t for t in fire_times if ZERO <= ft - t <= horizon]
            if hits:
                detected += 1
                lead_hours.append((ft - min(hits)).total_seconds() / 3600)
    span_days = (test["timestamp"].max() - test["timestamp"].min()).days or 1
    machine_weeks = test["machine_id"].nunique() * span_days / 7
    return {
        "failures": failures,
        "failures_alerted": detected,
        "alert_recall": round(detected / failures, 3) if failures else None,
        "alerts_fired": fires,
        "false_alerts": false_alerts,
        "alert_precision": round(1 - false_alerts / fires, 3) if fires else None,
        "false_alerts_per_machine_week": round(false_alerts / machine_weeks, 2),
        "median_lead_time_h": round(float(np.median(lead_hours)), 1) if lead_hours else None,
    }


def train_model(
    df: pd.DataFrame,
    threshold: float = 0.7,
    consecutive: int = 3,
    margin: float = 0.15,
    n_estimators: int = 120,
    seed: int = 0,
) -> ModelBundle:
    features = build_features(df)
    y = df["fail_within_24h"].to_numpy()

    cut = df["timestamp"].quantile(0.7)
    train_mask = (df["timestamp"] < cut - EMBARGO).to_numpy()
    test_mask = (df["timestamp"] >= cut).to_numpy()

    pipe = make_pipeline(n_estimators, seed).fit(features[train_mask], y[train_mask])
    proba = pipe.predict_proba(features[test_mask])[:, 1]
    y_test, pred = y[test_mask], proba >= threshold
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

    metrics = {
        "rows_train": int(train_mask.sum()),
        "rows_test": int(test_mask.sum()),
        "positive_rate_test": round(float(y_test.mean()), 3),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "threshold": threshold,
        "precision_at_threshold": round(float(tp / (tp + fp)), 3) if tp + fp else None,
        "recall_at_threshold": round(float(tp / (tp + fn)), 3) if tp + fn else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "alerting": evaluate_alerting(df[test_mask], proba, threshold, consecutive, margin),
    }
    importances = pipe.named_steps["model"].feature_importances_
    metrics["top_features"] = {
        FEATURE_NAMES[i]: round(float(importances[i]), 4) for i in np.argsort(importances)[::-1][:10]
    }

    healthy = df.loc[train_mask & (y == 0), list(SENSORS)]
    baseline = {s: {"mean": float(healthy[s].mean()), "std": float(healthy[s].std() or 1.0)} for s in SENSORS}

    # refit on all labelled history for the shipped model; metrics above stay honest (held-out)
    final = make_pipeline(n_estimators, seed).fit(features, y)
    version = f"{__version__}-{datetime.now(timezone.utc):%Y%m%d%H%M}"
    return ModelBundle(final, FEATURE_NAMES, baseline, metrics, version)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--machines", type=int, default=8)
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--estimators", type=int, default=120)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    log.info("simulating %d machines x %d days (%d min cadence)", args.machines, args.days, STEP_MINUTES)
    df = generate_dataset(args.machines, args.days, args.seed)
    log.info("%d rows, %d failures, %.1f%% positive", len(df), df["failure_event"].sum(), 100 * df["fail_within_24h"].mean())

    bundle = train_model(df, threshold=args.threshold, n_estimators=args.estimators)
    bundle.save(args.out / "model.joblib")
    (args.out / "metrics.json").write_text(json.dumps({"version": bundle.version, **bundle.metrics}, indent=2))
    print(json.dumps(bundle.metrics, indent=2))
    log.info("saved %s", args.out / "model.joblib")


if __name__ == "__main__":
    main()
