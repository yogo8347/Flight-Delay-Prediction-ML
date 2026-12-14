import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flight_delay import model as M  # noqa: E402
from flight_delay.synth import make  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return make(n_carriers=5, n_airports=12, years=range(2019, 2024), seed=1)


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory, raw):
    M.PARAMS = {**M.PARAMS, "n_estimators": 40, "min_child_samples": 20}
    artifact, metrics = M.train(raw)
    out = tmp_path_factory.mktemp("model")
    M.save(artifact, metrics, out, "synthetic", None, len(raw))
    return out


@pytest.fixture()
def query():
    return {"carrier": "C1", "airport": "A03", "month": 7, "arr_flights": 500, "lag_rate": 0.3, "lag_rate12": 0.28,
            "lag_delay": 12.0, "lag_delay12": 11.0}
