"""Synthetic data in the BTS schema, for tests, CI and demos. NOT real data and not for reporting results."""
import numpy as np
import pandas as pd


def make(n_carriers=6, n_airports=25, years=range(2018, 2024), seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    carriers = [f"C{i}" for i in range(n_carriers)]
    airports = [f"A{i:02d}" for i in range(n_airports)]
    c_eff = dict(zip(carriers, rng.normal(0, 0.4, n_carriers)))
    a_eff = dict(zip(airports, rng.normal(0, 0.5, n_airports)))
    rows = []
    for y in years:
        for m in range(1, 13):
            season = 0.5 * np.cos((m - 7) / 12 * 2 * np.pi)           # summer worse
            for c in carriers:
                for a in airports:
                    if rng.random() < 0.15:
                        continue
                    n = int(rng.integers(30, 2000))
                    p = 1 / (1 + np.exp(-(-1.4 + c_eff[c] + a_eff[a] + season)))
                    late = rng.binomial(n, p)
                    rows.append((y, m, c, a, float(n), float(late), float(late * rng.uniform(40, 90))))
    return pd.DataFrame(rows, columns=["year", "month", "carrier", "airport", "arr_flights", "arr_del15", "arr_delay"])
