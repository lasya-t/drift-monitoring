"""Weekly checks a team might run on a churn model, each judged against what was really planted."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from evidently import Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from driftmon.data import FEATURES

NUMERIC = [f for f in FEATURES if f != "contract"]
CONTRACTS = ["month-to-month", "one-year", "two-year"]
LABEL_LAG_WEEKS = 4  # churn is only known a month later


def _X(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    X["contract"] = X.contract.map({c: i for i, c in enumerate(CONTRACTS)})
    return X


def train(ref: pd.DataFrame) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(categorical_features=[FEATURES.index("contract")], random_state=0).fit(
        _X(ref), ref.churned)


def predict(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(_X(df))[:, 1]


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population stability index on reference deciles. Above 0.2 is the usual 'investigate' line."""
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def evidently_drift(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    """Evidently's default preset: per-column drift, picking the test by sample size and type."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snap = Report([DataDriftPreset()]).run(current_data=cur[FEATURES], reference_data=ref[FEATURES])
    out = {}
    for m in snap.dict()["metrics"]:
        cfg = m["config"]
        if cfg["type"].endswith("ValueDrift"):
            v, thr = m["value"], cfg["threshold"]
            # p-value methods drift when below the threshold, distance methods when above it
            drifted = v < thr if "p_value" in cfg["method"] else v >= thr
            out[cfg["column"]] = {"method": cfg["method"], "value": v, "drifted": bool(drifted)}
    return out


def evidently_value(ref: pd.Series, cur: pd.Series, method: str) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snap = Report([ValueDrift(column="x", method=method)]).run(
            current_data=pd.DataFrame({"x": cur}), reference_data=pd.DataFrame({"x": ref}))
    return float(snap.dict()["metrics"][0]["value"])


def quality(ref: pd.DataFrame, cur: pd.DataFrame) -> list[str]:
    """Plain rules: null rate and values outside anything seen in training (with 50% headroom)."""
    issues = []
    for f in NUMERIC:
        nulls = cur[f].isna().mean()
        if nulls > ref[f].isna().mean() + 0.02:
            issues.append(f"{f} {nulls:.0%} null")
        hi = ref[f].max() * 1.5
        out = (cur[f] > hi).mean()
        if out > 0.01:
            issues.append(f"{f} {out:.0%} above {hi:.0f}")
    return issues


def weekly(ref: pd.DataFrame, weeks: dict[int, pd.DataFrame]) -> pd.DataFrame:
    model = train(ref)
    ref_pred = predict(model, ref)
    rows = []
    for w, cur in weeks.items():
        ev = evidently_drift(ref, cur)
        p = predict(model, cur)
        psis = {f: psi(ref[f].to_numpy(float), cur[f].to_numpy(float)) for f in NUMERIC}
        rows.append({
            "week": w,
            "evidently_drifted": ",".join(c for c, d in ev.items() if d["drifted"]) or "-",
            "psi_over_0.2": ",".join(f for f, v in psis.items() if v > 0.2) or "-",
            "data_gb_psi": round(psis["data_gb"], 3),
            "prediction_psi": round(psi(ref_pred, p), 3),
            "mean_score": round(float(p.mean()), 3),
            "quality_issues": "; ".join(quality(ref, cur)) or "-",
            # known only LABEL_LAG_WEEKS later:
            "actual_churn": round(float(cur.churned.mean()), 3),
            "auc": round(roc_auc_score(cur.churned, p), 3),
            "auc_known_in_week": w + LABEL_LAG_WEEKS,
        })
    return pd.DataFrame(rows)
