#!/usr/bin/env python3
"""Compares the speed with XGBoost: the same models, the same rows, one thread each, release build.

    pip install xgboost==3.5.0 numpy && python3 tools/versus.py

Needs Clang, which Blood needs anyway. Python only trains and starts the two programs.
"""
import pathlib
import subprocess
import tempfile

import numpy as np
import xgboost as xgb

HERE = pathlib.Path(__file__).resolve().parent
ROWS = 10_000
CATEGORIES = [24, 7, 12, 40, 300, 3]  # how many in each of the first columns, if there are any

# Trees, depth, columns, and whether there are categories.
FORESTS = [(40, 4, 4, False), (500, 6, 20, False), (1500, 8, 20, False), (40, 4, 20, True), (500, 6, 20, True)]


def rows_like(seed, n, width, mixed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, width)).astype("f4")
    if mixed:
        for c, many in enumerate(CATEGORIES):
            x[:, c] = rng.integers(0, many, n)
    y = 100 * np.sin(x[:, 0]) + 20 * x[:, 1] * x[:, 2] + 10 * x[:, 3:].sum(axis=1) + rng.normal(size=n)
    if mixed:
        worth = np.random.default_rng(3).normal(size=(len(CATEGORIES), max(CATEGORIES)))
        y = 10 * x[:, 6:].sum(axis=1) + 30 * sum(w[x[:, c].astype(int)] for c, w in enumerate(worth))
    x[rng.random(x.shape) < 0.05] = np.nan
    return x, y


def main():
    lib = pathlib.Path(xgb.__file__).parent / "lib" / "libxgboost.so"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        subprocess.run(["clang", "-O2", HERE / "versus.c", "-o", tmp / "versus", "-lm", "-ldl"], check=True)
        subprocess.run(["blood", "build", "transilvania_examples.speed.main", "-o", tmp / "speed"],
                       cwd=HERE.parent, check=True, stdout=subprocess.DEVNULL)
        for trees, depth, width, mixed in FORESTS:
            x, y = rows_like(1, 20_000, width, mixed)
            kinds = ["c" if mixed and c < len(CATEGORIES) else "q" for c in range(width)]
            table = xgb.DMatrix(x, y, feature_types=kinds, enable_categorical=True)
            m = xgb.train({"max_depth": depth, "eta": 0.1, "seed": 0}, table, trees)
            m.save_model(tmp / "model.json")
            rows_like(2, ROWS, width, mixed)[0].tofile(tmp / "rows.f32")
            print(f"\n{trees} trees, depth {depth}, {width} columns{', 6 of them categories' if mixed else ''}", flush=True)
            subprocess.run([tmp / "versus", lib, tmp / "model.json", tmp / "rows.f32", str(width)], check=True)
            subprocess.run([tmp / "speed", tmp / "model.json", tmp / "rows.f32"], check=True)


main()
