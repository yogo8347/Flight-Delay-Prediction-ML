"""Loading the BTS 'Airline_Delay_Cause' file and building leak-free features.

Unit of prediction: one (carrier, airport, month) row. We predict, BEFORE the month starts:
  * delayed_month      - did more than 10% of that carrier's arrivals at that airport arrive 15+ minutes late?
  * avg_delay_minutes  - total arrival delay minutes / arriving flights.

Features may only use what is known before the month: carrier, airport, calendar month, the scheduled number of
arrivals, and delay history from EARLIER months (last month, and the same month a year earlier). Same-month
cancel/divert rates and per-cause delay counts are NOT used: they are only known after the month ends and
would leak the answer (the original notebook's regressor used them, see README).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ["year", "month", "carrier", "airport", "arr_flights", "arr_del15", "arr_delay"]
DELAY_SHARE = 0.10                      # a month counts as 'delayed' when more than 10% of arrivals were 15+ min late
CATEGORICAL = ["carrier", "airport"]
LAGS = ["lag_rate", "lag_rate12", "lag_delay", "lag_delay12"]
FEATURES = ["month", "arr_flights"] + CATEGORICAL + LAGS


def load_raw(path_or_df) -> pd.DataFrame:
    df = path_or_df.copy() if isinstance(path_or_df, pd.DataFrame) else pd.read_csv(path_or_df)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")
    df = df.dropna(subset=["arr_flights", "arr_del15", "arr_delay"])
    df = df[df["arr_flights"] > 0].copy()                       # 341 rows in the BTS file have no flights
    df["carrier"] = df["carrier"].astype(str)
    df["airport"] = df["airport"].astype(str)
    return df.drop_duplicates(["year", "month", "carrier", "airport"], keep="last").reset_index(drop=True)


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Add targets, a month index `t` and exact-lag features (t-1 and t-12; NaN when that month is absent)."""
    d = df.copy()
    d["t"] = d["year"] * 12 + d["month"] - 1
    d["delay_rate"] = d["arr_del15"] / d["arr_flights"]
    d["avg_delay_minutes"] = d["arr_delay"] / d["arr_flights"]
    d["delayed_month"] = (d["delay_rate"] > DELAY_SHARE).astype(int)
    hist = d[["carrier", "airport", "t", "delay_rate", "avg_delay_minutes"]]
    for k, (rate, delay) in {1: ("lag_rate", "lag_delay"), 12: ("lag_rate12", "lag_delay12")}.items():
        h = hist.assign(t=hist["t"] + k).rename(columns={"delay_rate": rate, "avg_delay_minutes": delay})
        d = d.merge(h, on=["carrier", "airport", "t"], how="left")
    return d


def time_split(d: pd.DataFrame, test_share: float = 0.2):
    """Chronological split on whole months: train on the past, test on the future."""
    months = np.sort(d["t"].unique())
    cut = months[int(len(months) * (1 - test_share)) - 1]
    return d[d["t"] <= cut], d[d["t"] > cut], int(cut)


def to_matrix(d: pd.DataFrame, levels: dict) -> pd.DataFrame:
    X = d[FEATURES].copy()
    numeric = [c for c in FEATURES if c not in CATEGORICAL]
    X[numeric] = X[numeric].apply(pd.to_numeric, errors="coerce").astype(float)   # None/null -> NaN, never object dtype
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=levels[c])      # unseen code -> NaN category
    return X
