"""python -m flight_delay.train --data Airline_Delay_Cause.csv --out model     (or --synthetic for a demo model)"""
import argparse
import json
from pathlib import Path

from .data import load_raw
from .model import save, train
from .synth import make


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Airline_Delay_Cause.csv")
    ap.add_argument("--out", default="model")
    ap.add_argument("--synthetic", action="store_true", help="train on synthetic data (demo/CI only; metrics are meaningless)")
    a = ap.parse_args()
    if a.synthetic:
        raw, label, blob = make(), "SYNTHETIC - demo only", None
    else:
        raw, label, blob = a.data, Path(a.data).name, Path(a.data).read_bytes()
    artifact, metrics = train(raw)
    n = len(load_raw(raw))
    meta = save(artifact, metrics, Path(a.out), label, blob, n)
    print(json.dumps({"model_version": meta["model_version"], "data": label, "holdout_metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
