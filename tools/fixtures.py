#!/usr/bin/env python3
"""Trains the small XGBoost models that the tests and the demo use. All data is made up.

    pip install xgboost numpy && python3 tools/fixtures.py
"""
import json
import pathlib

import numpy as np
import xgboost as xgb

OUT = pathlib.Path(__file__).resolve().parent.parent / "fixtures"
NAMES = ["hour", "weekday", "temperature", "cloud"]


def data(seed, n):
    rng = np.random.default_rng(seed)
    x = np.c_[rng.integers(0, 24, n), rng.integers(0, 7, n), rng.normal(8, 9, n), rng.random(n)].astype("f4")
    load = 300 + 80 * np.sin((x[:, 0] - 6) / 24 * 2 * np.pi) - 40 * (x[:, 1] > 4) - 3 * x[:, 2] + 30 * x[:, 3]
    load = (load + rng.normal(0, 5, n)).astype("f4")
    x[rng.random(x.shape) < 0.05] = np.nan
    return x, load


def save(name, params, label, rounds=40):
    x, load = data(1, 4000)
    test, _ = data(2, 250)
    m = xgb.train({"max_depth": 4, "eta": 0.2, "seed": 0, **params},
                  xgb.DMatrix(x, label(load), feature_names=NAMES), rounds)
    m.save_model(OUT / f"{name}.json")
    want = m.predict(xgb.DMatrix(test, feature_names=NAMES))
    rows = [[None if np.isnan(v) else float(v) for v in r] for r in test]
    (OUT / f"{name}.cases.json").write_text(json.dumps({"rows": rows, "want": [float(v) for v in want]}))


OUT.mkdir(exist_ok=True)
save("load", {"objective": "reg:squarederror"}, lambda y: y)
save("peak", {"objective": "binary:logistic"}, lambda y: (y > 340).astype("f4"))
save("calls", {"objective": "count:poisson"}, lambda y: np.round(y / 40).astype("f4"))
# A high gamma gives uneven trees, some of them a single leaf.
save("pruned", {"objective": "reg:squarederror", "gamma": 2000, "max_depth": 6}, lambda y: y)
print("xgboost", xgb.__version__, *(f"{p.name}:{p.stat().st_size}" for p in sorted(OUT.iterdir())))
