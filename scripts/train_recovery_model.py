"""Time-split calibrated recovery model trained only on observed simulator outcomes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from recova.model_features import FEATURE_COLUMNS, TARGET_COLUMN, TIMESTAMP_COLUMN

CATEGORICAL_FEATURES = ["decline_subtype", "amount_bucket", "customer_segment"]
NUMERIC_FEATURES = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_FEATURES]


def time_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = frame.sort_values(TIMESTAMP_COLUMN, kind="stable").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * 0.70)
    calibration_end = int(n * 0.85)
    train, calibration, validation = (ordered.iloc[:train_end].copy(),
                                      ordered.iloc[train_end:calibration_end].copy(),
                                      ordered.iloc[calibration_end:].copy())
    if min(len(train), len(calibration), len(validation)) == 0:
        raise ValueError("not enough rows for the time-based train/calibration/validation split")
    if not (train[TIMESTAMP_COLUMN].max() < calibration[TIMESTAMP_COLUMN].min() <
            validation[TIMESTAMP_COLUMN].min()):
        raise ValueError("time split overlaps or leaks timestamps")
    return train, calibration, validation


def _model(seed: int) -> Pipeline:
    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ("numeric", "passthrough", NUMERIC_FEATURES),
    ], remainder="drop")
    classifier = HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, l2_regularization=1.0,
        random_state=seed, early_stopping=False,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def _metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
    }


def train_model(data_path: str | Path, artifact_dir: str | Path = "models", seed: int = 50_000,
                permutation_repeats: int = 3) -> dict:
    frame = pd.read_csv(data_path)
    required = {*FEATURE_COLUMNS, TIMESTAMP_COLUMN, TARGET_COLUMN}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"training dataset is missing required columns: {sorted(missing)}")
    forbidden = [column for column in FEATURE_COLUMNS if any(
        token in column.lower() for token in ("ground_truth", "probability", "simulator", "hidden"))]
    if forbidden:
        raise ValueError(f"internal simulator columns cannot be model features: {forbidden}")
    train, calibration, validation = time_split(frame)
    X_train, y_train = train[FEATURE_COLUMNS], train[TARGET_COLUMN].astype(int).to_numpy()
    X_cal, y_cal = calibration[FEATURE_COLUMNS], calibration[TARGET_COLUMN].astype(int).to_numpy()
    X_val, y_val = validation[FEATURE_COLUMNS], validation[TARGET_COLUMN].astype(int).to_numpy()
    model = _model(seed)
    model.fit(X_train, y_train)
    raw_cal = model.predict_proba(X_cal)[:, 1]
    calibrator = LogisticRegression(random_state=seed, solver="lbfgs")
    calibrator.fit(raw_cal.reshape(-1, 1), y_cal)
    calibrated = calibrator.predict_proba(model.predict_proba(X_val)[:, 1].reshape(-1, 1))[:, 1]

    # Subtype-only baseline is estimated from the training slice and evaluated on later validation data.
    subtype_rates = train.groupby("decline_subtype")[TARGET_COLUMN].mean().astype(float).to_dict()
    global_rate = float(y_train.mean())
    baseline = validation["decline_subtype"].map(subtype_rates).fillna(global_rate).to_numpy(dtype=float)

    importance = permutation_importance(model, X_val, y_val, scoring="roc_auc",
                                        n_repeats=permutation_repeats, random_state=seed, n_jobs=1)
    importances = [{"feature": name, "mean": float(mean), "std": float(std)}
                   for name, mean, std in zip(FEATURE_COLUMNS, importance.importances_mean,
                                              importance.importances_std)]
    importances.sort(key=lambda item: (-item["mean"], item["feature"]))
    metrics = {
        "seed": seed,
        "dataset": str(data_path),
        "feature_columns": FEATURE_COLUMNS,
        "split": {
            "method": "chronological 70/15/15 train/calibration/validation",
            "train_rows": len(train), "calibration_rows": len(calibration), "validation_rows": len(validation),
            "train_start": str(train[TIMESTAMP_COLUMN].min()),
            "train_end": str(train[TIMESTAMP_COLUMN].max()),
            "calibration_start": str(calibration[TIMESTAMP_COLUMN].min()),
            "calibration_end": str(calibration[TIMESTAMP_COLUMN].max()),
            "validation_start": str(validation[TIMESTAMP_COLUMN].min()),
            "validation_end": str(validation[TIMESTAMP_COLUMN].max()),
            "timestamps_disjoint": True,
        },
        "validation_metrics": _metrics(y_val, calibrated),
        "subtype_only_baseline": _metrics(y_val, baseline),
        "permutation_feature_importance": importances,
        "calibration": {"method": "sigmoid logistic calibration on separate calibration slice",
                        "n_bins": 10},
    }
    output = Path(artifact_dir)
    output.mkdir(parents=True, exist_ok=True)
    dump({"model": model, "calibrator": calibrator, "feature_columns": FEATURE_COLUMNS,
          "top_factors": importances[:5], "metrics": metrics, "subtype_rates": subtype_rates,
          "global_rate": global_rate}, output / "recovery_model.joblib", compress=3)
    (output / "recovery_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n",
                                                   encoding="utf-8")
    fraction_positive, mean_predicted = calibration_curve(y_val, calibrated, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.plot(mean_predicted, fraction_positive, marker="o", label="ReCova calibrated model")
    ax.set(xlabel="Mean predicted recovery probability", ylabel="Observed recovery rate",
           title="Validation calibration curve")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output / "calibration_curve.png", dpi=140)
    plt.close(fig)
    return metrics


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/recovery_history_seed_50000_n_20000.csv")
    parser.add_argument("--seed", type=int, default=50_000)
    parser.add_argument("--permutation-repeats", type=int, default=3)
    args = parser.parse_args()
    metrics = train_model(args.data, seed=args.seed, permutation_repeats=args.permutation_repeats)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print("Saved models/recovery_model.joblib, models/recovery_metrics.json, models/calibration_curve.png")


if __name__ == "__main__":
    main()
