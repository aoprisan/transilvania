#!/usr/bin/env python3
"""Trains the small XGBoost and LightGBM models that the tests and the demo use. All data is made up.

    pip install xgboost==3.5.0 lightgbm==4.7.0 numpy && python3 tools/fixtures.py
"""
import json
import re
import pathlib

import lightgbm as lgb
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
# XGBoost 3.5 saves dropout models under the name "gbtree" too. Only `weight_drop` tells them apart.
save("dart", {"objective": "reg:squarederror", "rate_drop": 0.3}, lambda y: y, 10)
# A base score outside [1e-6, 1 - 1e-6] is clamped before it becomes a margin.
save("rare", {"objective": "binary:logistic", "base_score": 1e-9, "max_delta_step": 1}, lambda y: (y > 340).astype("f4"), 5)
# Margins far below -88.7, where the exponential of an `f32` overflows and XGBoost stops short of 0.
save("sure", {"objective": "binary:logistic", "eta": 100}, lambda y: (y > 340).astype("f4"), 2)


def save_lgb(name, params, label, rounds=20, holes=0.05, zeros=0.0, change=None, **data_args):
    """LightGBM works in f64, so the rows are f64 too. Every threshold is hit exactly at least once."""
    rng = np.random.default_rng(3)

    def rows(seed, n):
        x, y = data(seed, n)
        x = np.where(np.isnan(x), rng.normal(5, 3, x.shape), x.astype("f8") + rng.normal(0, 1e-9, x.shape))
        x[rng.random(x.shape) < zeros] = 0
        x[rng.random(x.shape) < holes] = np.nan
        return (x, y) if change is None else change(x, y)

    x, y = rows(1, 4000)
    test, _ = rows(2, 250)
    m = lgb.train({"num_leaves": 12, "seed": 0, "deterministic": True, "num_threads": 1, "verbose": -1, **params},
                  lgb.Dataset(x, label(y), feature_name=NAMES, **data_args), rounds)
    m.save_model(OUT / f"{name}.txt")
    # The file is the judge, not the model in memory.
    m = lgb.Booster(model_file=OUT / f"{name}.txt")
    text = (OUT / f"{name}.txt").read_text()
    splits = [(int(f), float(t)) for fs, ts in zip(re.findall("^split_feature=(.*)", text, re.M),
                                                   re.findall("^threshold=(.*)", text, re.M))
              for f, t in zip(fs.split(), ts.split())]
    extra = np.resize(test, (len(splits) + 40, 4)).copy()
    for row, (f, t) in zip(extra, splits):
        row[f] = t if np.isfinite(t) else 1e308
    # Around zero, and missing values where the training data had none.
    for i, v in enumerate([0.0, 1e-36, -1e-36, 1e-35, float(np.float32(1e-35)), 2e-35, -2e-35, np.nan, 1e300, -1e300] * 4):
        extra[len(splits) + i, i // 10] = v
    test = np.r_[test, extra]
    want = m.predict(test)
    rows = [[None if np.isnan(v) else float(v) for v in r] for r in test]
    (OUT / f"{name}.cases.json").write_text(json.dumps({"rows": rows, "want": [float(v) for v in want]}))


# What counts as missing: nothing, NaN, or zero.
save_lgb("lgb_none", {"objective": "regression"}, lambda y: y, holes=0)
save_lgb("lgb_nan", {"objective": "regression"}, lambda y: y, zeros=0.05)
save_lgb("lgb_zero", {"objective": "regression", "zero_as_missing": True}, lambda y: y, zeros=0.1)
save_lgb("lgb_forest", {"objective": "regression", "boosting": "rf", "bagging_freq": 1, "bagging_fraction": 0.6},
         lambda y: y, 10)
save_lgb("lgb_binary", {"objective": "binary", "sigmoid": 0.7}, lambda y: y > 340, 10)
save_lgb("lgb_poisson", {"objective": "poisson"}, lambda y: np.round(y / 40), 10)
save_lgb("lgb_sqrt", {"objective": "regression", "reg_sqrt": True}, lambda y: y - 300, 10)
save_lgb("lgb_dart", {"objective": "regression", "boosting": "dart", "drop_rate": 0.5}, lambda y: y, 10)


def gone(x, y):
    """The cloud sensor says something only by being silent. LightGBM writes `inf` as the threshold."""
    x[np.random.default_rng(4).random(len(x)) < 0.4, 3] = np.nan
    return x, y + 200 * np.isnan(x[:, 3])


save_lgb("lgb_gone", {"objective": "regression"}, lambda y: y, 5, change=gone)
# These have to be refused.
save_lgb("lgb_linear", {"objective": "regression", "linear_tree": True, "num_leaves": 4}, lambda y: y, 2)
save_lgb("lgb_category", {"objective": "regression", "num_leaves": 4}, lambda y: y, 2,
         change=lambda x, y: (np.c_[np.nan_to_num(x[:, 0]).round().clip(0, 23), x[:, 1:]], y),
         categorical_feature=["hour"])
for name in ("lgb_linear", "lgb_category", "dart"):
    (OUT / f"{name}.cases.json").unlink()
print("lightgbm", lgb.__version__)
print("xgboost", xgb.__version__, *(f"{p.name}:{p.stat().st_size}" for p in sorted(OUT.iterdir())))
