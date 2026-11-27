"""How the drift tests behave with sample size and on weeks where nothing changed."""
from __future__ import annotations

import numpy as np
import pandas as pd

from driftmon.data import customers, reference
from driftmon.monitor import NUMERIC, evidently_drift, evidently_value, psi


def sample_size(shift: float = 0.02, sizes=(500, 1_000, 5_000, 50_000), seed: int = 3) -> pd.DataFrame:
    """A 2% rise in data use, which no one would act on, tested at different batch sizes."""
    ref = reference(50_000)
    rows = []
    for n in sizes:
        rng = np.random.default_rng(seed)
        cur = customers(n, rng, data_scale=1 + shift)
        ev = evidently_drift(ref, cur)["data_gb"]
        rows.append({"rows_per_batch": n, "evidently_default_method": ev["method"], "value": round(ev["value"], 4),
                     "evidently_flags": ev["drifted"],
                     "ks_p_value": round(evidently_value(ref.data_gb, cur.data_gb, "ks"), 4),
                     "psi": round(psi(ref.data_gb.to_numpy(), cur.data_gb.to_numpy()), 4)})
    return pd.DataFrame(rows)


def false_alarms(n: int = 5_000, trials: int = 40) -> pd.DataFrame:
    """Batches drawn from the same distribution as the reference: any alarm is a false one. Evidently's
    default (a distance with a fixed threshold) against a KS test at p < 0.05 on each numeric column."""
    ref = reference()
    default_weeks = ks_weeks = default_cols = ks_cols = 0
    for t in range(trials):
        cur = customers(n, np.random.default_rng(1000 + t))
        ev = evidently_drift(ref, cur)
        d = sum(v["drifted"] for v in ev.values())
        k = sum(evidently_value(ref[f], cur[f], "ks") < 0.05 for f in NUMERIC)
        default_weeks += d > 0
        ks_weeks += k > 0
        default_cols += d
        ks_cols += k
    return pd.DataFrame([
        {"test": "evidently default (" + ev["data_gb"]["method"] + ")",
         "weeks_with_a_false_alarm": f"{default_weeks}/{trials}", "column_false_alarm_rate": round(default_cols / (trials * 5), 3)},
        {"test": "KS p < 0.05 on 4 numeric columns",
         "weeks_with_a_false_alarm": f"{ks_weeks}/{trials}", "column_false_alarm_rate": round(ks_cols / (trials * 4), 3)}])
