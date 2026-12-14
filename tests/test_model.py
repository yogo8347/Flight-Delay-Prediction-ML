import numpy as np
import pytest

from flight_delay.model import Scorer, UnknownCode


def test_metrics_recorded_and_beat_trivial_baselines(trained_dir):
    m = Scorer(trained_dir).metadata["holdout_metrics"]
    c, r = m["classification"], m["regression"]
    assert c["roc_auc"] > 0.6 and c["brier"] < c["brier_constant"]
    assert c["roc_auc"] > max(c["baseline_roc_auc"].values()) - 0.02
    assert r["mae"] < r["baseline_mae"]["train_mean"] * 1.05
    assert m["test_period"][0] > m["test_starts_after_month_index"]


def test_scores_are_deterministic_and_bounded(trained_dir, query):
    s = Scorer(trained_dir)
    a, b = s.score([query]), s.score([query])
    assert a == b
    assert 0 <= a[0]["probability_delayed_month"] <= 1 and a[0]["expected_avg_delay_minutes"] >= 0
    assert a[0]["used_delay_history"] is True


def test_history_is_optional_and_flagged(trained_dir, query):
    for k in ("lag_rate", "lag_rate12", "lag_delay", "lag_delay12"):
        query[k] = None
    r = Scorer(trained_dir).score([query])[0]
    assert r["used_delay_history"] is False and 0 <= r["probability_delayed_month"] <= 1


def test_worse_history_means_higher_risk(trained_dir, query):
    s = Scorer(trained_dir)
    good = {**query, "lag_rate": 0.02, "lag_rate12": 0.02, "lag_delay": 2.0, "lag_delay12": 2.0}
    bad = {**query, "lag_rate": 0.7, "lag_rate12": 0.7, "lag_delay": 60.0, "lag_delay12": 60.0}
    pg, pb = (r["probability_delayed_month"] for r in s.score([good, bad]))
    assert pb > pg


def test_unknown_codes_are_refused_not_guessed(trained_dir, query):
    with pytest.raises(UnknownCode):
        Scorer(trained_dir).score([{**query, "airport": "ZZZ"}])
    with pytest.raises(UnknownCode):
        Scorer(trained_dir).score([{**query, "carrier": "??"}])


def test_regressor_never_negative(trained_dir, query):
    out = Scorer(trained_dir).score([{**query, "lag_delay": 0.0, "lag_delay12": 0.0, "lag_rate": 0.0, "lag_rate12": 0.0}])
    assert np.all([o["expected_avg_delay_minutes"] >= 0 for o in out])


def test_overfit_gap_is_reported(trained_dir):
    c = Scorer(trained_dir).metadata["holdout_metrics"]["classification"]
    assert c["train_roc_auc"] >= c["roc_auc"] - 0.02                     # measured, not hidden


def test_unseen_carrier_airport_pair_is_flagged(trained_dir, query, raw):
    s = Scorer(trained_dir)
    assert s.score([query])[0]["known_route"] is True or (query["carrier"], query["airport"]) not in set(map(tuple, s.a["routes"]))
    seen = {(c, a) for c, a in zip(raw["carrier"], raw["airport"])}
    missing = [(c, a) for c in s.carriers for a in s.airports if (c, a) not in seen]
    if missing:                                                       # synthetic data drops ~15% of rows, not whole pairs
        c, a = missing[0]
        assert s.score([{**query, "carrier": c, "airport": a}])[0]["known_route"] is False
    assert s.score([{**query, "carrier": s.a["routes"][0][0], "airport": s.a["routes"][0][1]}])[0]["known_route"] is True
