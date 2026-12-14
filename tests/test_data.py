import numpy as np
import pandas as pd
import pytest

from flight_delay import data


def frame(rows):
    return pd.DataFrame(rows, columns=["year", "month", "carrier", "airport", "arr_flights", "arr_del15", "arr_delay"])


def test_load_drops_rows_without_flights_and_duplicates():
    df = frame([(2020, 1, "AA", "JFK", 100, 20, 1000), (2020, 2, "AA", "JFK", 0, 0, 0), (2020, 3, "AA", "JFK", None, None, None),
                (2020, 1, "AA", "JFK", 100, 25, 1200)])
    out = data.load_raw(df)
    assert len(out) == 1 and out.iloc[0]["arr_del15"] == 25            # kept the last duplicate


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="missing required columns"):
        data.load_raw(pd.DataFrame({"year": [2020]}))


def test_targets_match_definition_and_threshold_is_strict():
    d = data.build(data.load_raw(frame([(2020, 1, "AA", "JFK", 100, 10, 500), (2020, 2, "AA", "JFK", 100, 11, 500)])))
    assert d["delayed_month"].tolist() == [0, 1]                         # exactly 10% is NOT delayed; "more than 10%"
    assert np.allclose(d["avg_delay_minutes"], 5.0)


def test_lags_use_only_earlier_months_and_exact_gaps():
    rows = [(2020, 1, "AA", "JFK", 100, 10, 100), (2020, 2, "AA", "JFK", 100, 20, 200), (2020, 4, "AA", "JFK", 100, 40, 400),
            (2021, 1, "AA", "JFK", 100, 30, 300), (2020, 2, "UA", "JFK", 100, 90, 900)]
    d = data.build(data.load_raw(frame(rows))).set_index(["carrier", "airport", "year", "month"])
    assert d.loc[("AA", "JFK", 2020, 2), "lag_rate"] == 0.10             # January's rate
    assert np.isnan(d.loc[("AA", "JFK", 2020, 4), "lag_rate"])           # March missing -> NaN, never a stale value
    assert d.loc[("AA", "JFK", 2021, 1), "lag_rate12"] == 0.10           # same month a year earlier
    assert np.isnan(d.loc[("AA", "JFK", 2020, 1), "lag_rate"])           # first month has no history
    assert np.isnan(d.loc[("UA", "JFK", 2020, 2), "lag_rate"])           # other carriers' rows never leak across pairs


def test_time_split_is_chronological_and_has_no_overlap(raw):
    d = data.build(data.load_raw(raw))
    tr, te, cut = data.time_split(d)
    assert tr["t"].max() < te["t"].min() and tr["t"].max() == cut
    assert 0.15 < len(te) / len(d) < 0.25


def test_features_exclude_same_month_outcomes():
    forbidden = {"arr_del15", "arr_delay", "carrier_ct", "weather_ct", "nas_ct", "security_ct", "late_aircraft_ct",
                 "arr_cancelled", "arr_diverted", "carrier_delay", "weather_delay", "nas_delay", "delay_rate", "avg_delay_minutes", "year"}
    assert not forbidden & set(data.FEATURES)
