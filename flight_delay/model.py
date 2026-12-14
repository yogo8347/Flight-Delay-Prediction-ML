"""Train, evaluate, save, load and score the two flight-delay models (classifier + regressor)."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)

from . import __version__
from .data import CATEGORICAL, FEATURES, build, load_raw, time_split, to_matrix

SEED = 42
ARTIFACT, METADATA = "flight_delay_models.joblib", "metadata.json"
# Chosen on a validation window INSIDE the training period (tune.py); the test window is never used for choices.
PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=200, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0)


def _clf(params):
    return LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=-1, **params)


def _reg(params):
    # L1 (median) loss: delay minutes are heavy-tailed (one row is 1,916 min/flight), and on a validation window
    # L1 gave MAE 5.43 vs 5.87 for squared error. Report MAE; R2 is dominated by the outliers.
    return LGBMRegressor(objective="regression_l1", random_state=SEED, verbose=-1, n_jobs=-1, **params)


def levels_of(d: pd.DataFrame) -> dict:
    return {c: sorted(d[c].unique().tolist()) for c in CATEGORICAL}


def evaluate(train: pd.DataFrame, test: pd.DataFrame, params: dict) -> dict:
    """Fit on `train`, score on the later `test` months, and compare with simple baselines."""
    lv = levels_of(pd.concat([train, test]))
    Xtr, Xte = to_matrix(train, lv), to_matrix(test, lv)
    clf = _clf(params).fit(Xtr, train["delayed_month"])
    p_tr, p_te = clf.predict_proba(Xtr)[:, 1], clf.predict_proba(Xte)[:, 1]
    y = test["delayed_month"]
    pair = train.groupby(["carrier", "airport"])["delayed_month"].mean()
    pair_p = test.set_index(["carrier", "airport"]).index.map(pair).to_numpy(dtype=float)
    pair_p = np.where(np.isnan(pair_p), train["delayed_month"].mean(), pair_p)
    lag_p = test["lag_rate"].fillna(train["delay_rate"].mean()).to_numpy()
    cold = to_matrix(test.assign(**{c: np.nan for c in ["lag_rate", "lag_rate12", "lag_delay", "lag_delay12"]}), lv)
    out = {"classification": {
        "test_prevalence": float(y.mean()), "train_prevalence": float(train["delayed_month"].mean()),
        "roc_auc": float(roc_auc_score(y, p_te)), "pr_auc": float(average_precision_score(y, p_te)),
        "brier": float(brier_score_loss(y, p_te)),
        "brier_constant": float(brier_score_loss(y, np.full(len(y), train["delayed_month"].mean()))),
        "train_roc_auc": float(roc_auc_score(train["delayed_month"], p_tr)),
        "roc_auc_no_history": float(roc_auc_score(y, clf.predict_proba(cold)[:, 1])),
        "baseline_roc_auc": {"carrier_airport_rate": float(roc_auc_score(y, pair_p)),
                             "last_month_rate": float(roc_auc_score(y, lag_p))}}}
    reg = _reg(params).fit(Xtr, train["avg_delay_minutes"])
    r_tr, r_te = reg.predict(Xtr), reg.predict(Xte)
    yt = test["avg_delay_minutes"]
    naive = test["lag_delay"].fillna(train["avg_delay_minutes"].mean())
    out["regression"] = {
        "mae": float(mean_absolute_error(yt, r_te)), "rmse": float(np.sqrt(mean_squared_error(yt, r_te))),
        "r2": float(r2_score(yt, r_te)), "train_mae": float(mean_absolute_error(train["avg_delay_minutes"], r_tr)),
        "train_r2": float(r2_score(train["avg_delay_minutes"], r_tr)),
        "baseline_mae": {"last_month_value": float(mean_absolute_error(yt, naive)),
                         "train_mean": float(mean_absolute_error(yt, np.full(len(yt), train["avg_delay_minutes"].mean()))),
                         "train_median": float(mean_absolute_error(yt, np.full(len(yt), train["avg_delay_minutes"].median())))},
        "baseline_r2_last_month": float(r2_score(yt, naive))}
    out["n_train"], out["n_test"] = int(len(train)), int(len(test))
    return out


def train(raw, params: dict | None = None):
    """Evaluate on the latest 20% of months, then refit on everything. Returns (artifact, metrics)."""
    params = params or PARAMS
    d = build(load_raw(raw))
    tr, te, cut = time_split(d)
    metrics = evaluate(tr, te, params)
    metrics["test_starts_after_month_index"] = cut
    metrics["test_period"] = [int(te["t"].min()), int(te["t"].max())]
    lv = levels_of(d)
    X = to_matrix(d, lv)
    artifact = {"classifier": _clf(params).fit(X, d["delayed_month"]), "regressor": _reg(params).fit(X, d["avg_delay_minutes"]),
                "levels": lv, "features": FEATURES,
                "routes": sorted(map(tuple, d[["carrier", "airport"]].drop_duplicates().values.tolist()))}
    return artifact, metrics


def save(artifact: dict, metrics: dict, out: Path, data_label: str, data_bytes: bytes | None, n_rows: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out / ARTIFACT)
    digest = hashlib.sha256(data_bytes).hexdigest() if data_bytes is not None else "synthetic"
    meta = {"model_version": f"{__version__}-{digest[:8]}", "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "algorithm": "LightGBM classifier + regressor", "params": PARAMS, "holdout_metrics": metrics, "data": data_label,
            "n_training_rows": n_rows, "training_data_sha256": digest, "features": FEATURES,
            "n_carriers": len(artifact["levels"]["carrier"]), "n_airports": len(artifact["levels"]["airport"]),
            "python": platform.python_version(), "lightgbm": lightgbm.__version__}
    (out / METADATA).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class UnknownCode(ValueError):
    pass


class Scorer:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.a = joblib.load(model_dir / ARTIFACT)
        self.metadata = json.loads((model_dir / METADATA).read_text(encoding="utf-8"))
        self.version = self.metadata["model_version"]

    @property
    def carriers(self):
        return self.a["levels"]["carrier"]

    @property
    def airports(self):
        return self.a["levels"]["airport"]

    def score(self, records: list[dict]) -> list[dict]:
        df = pd.DataFrame(records)
        for c in CATEGORICAL:
            bad = sorted(set(df[c]) - set(self.a["levels"][c]))
            if bad:
                raise UnknownCode(f"unknown {c} code(s): {bad}; see GET /options")
        X = to_matrix(df, self.a["levels"])
        p = self.a["classifier"].predict_proba(X)[:, 1]
        mins = np.clip(self.a["regressor"].predict(X), 0, None)          # delay minutes per flight cannot be negative
        have_history = df[["lag_rate", "lag_delay"]].notna().all(axis=1).to_numpy()
        routes = set(map(tuple, self.a["routes"]))
        known = [(c, a) in routes for c, a in zip(df["carrier"], df["airport"])]
        return [{"probability_delayed_month": round(float(a), 4), "expected_avg_delay_minutes": round(float(b), 2),
                 "used_delay_history": bool(h), "known_route": bool(k), "model_version": self.version}
                for a, b, h, k in zip(p, mins, have_history, known)]
