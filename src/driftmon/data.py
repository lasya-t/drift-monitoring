"""A churn model's inputs over twelve weeks, with known events planted in some of them.

week 1-4   nothing changes
week 5-6   harmless shift: customers use 10% more data (a new streaming bundle); churn behaviour is the same
week 7     upstream bug: monthly_charges arrives in cents instead of dollars
week 8     bug fixed
week 9-12  concept drift: a competitor targets month-to-month customers; inputs look exactly the same, but
           those customers now churn far more
week 11    on top of that, support_calls is missing for 25% of rows (a broken join)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["monthly_charges", "tenure_months", "data_gb", "support_calls", "contract"]
EVENTS = {5: "harmless shift", 6: "harmless shift", 7: "units bug", 9: "concept drift", 10: "concept drift",
          11: "concept drift + missing values", 12: "concept drift"}


def customers(n: int, rng, data_scale: float = 1.0) -> pd.DataFrame:
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.5, 0.3, 0.2])
    tenure = np.where(contract == "month-to-month", rng.gamma(1.5, 8, n), rng.gamma(3, 12, n)).round()
    return pd.DataFrame({
        "monthly_charges": rng.normal(65, 18, n).clip(20, 150).round(2),
        "tenure_months": tenure,
        "data_gb": (rng.lognormal(2.4, 0.6, n) * data_scale).round(1),
        "support_calls": rng.poisson(1.2, n).astype(float),
        "contract": contract,
    })


def churn_prob(df: pd.DataFrame, competitor: bool = False) -> np.ndarray:
    z = (-1.6 + 0.02 * (df.monthly_charges - 65) - 0.04 * df.tenure_months + 0.45 * df.support_calls.fillna(1.2)
         + np.where(df.contract == "month-to-month", 0.9, np.where(df.contract == "one-year", -0.4, -1.2)))
    if competitor:  # month-to-month customers who use a lot of data are the competitor's target
        z = z + np.where(df.contract == "month-to-month", 1.2 + 0.08 * (df.data_gb - 11), -0.3)
    return 1 / (1 + np.exp(-z))


def reference(n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = customers(n, rng)
    df["churned"] = rng.random(n) < churn_prob(df)
    return df


def week(w: int, n: int = 5_000, seed: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(seed + w)
    df = customers(n, rng, data_scale=1.10 if w in (5, 6) else 1.0)
    df["churned"] = rng.random(n) < churn_prob(df, competitor=w >= 9)  # labels use the real dollar values
    if w == 7:
        df["monthly_charges"] = (df.monthly_charges * 100).round()
    if w == 11:
        df.loc[rng.random(n) < 0.25, "support_calls"] = np.nan
    return df
