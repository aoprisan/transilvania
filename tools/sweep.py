#!/usr/bin/env python3
"""Trains many random models and compares every answer with the library that trained them.

    pip install xgboost==3.5.0 lightgbm==4.7.0 numpy && python3 tools/sweep.py [MODELS] [SEED]

MODELS is how many of each library, 1000 if left out. The tests are small and always the same; this
looks for what they do not think of. If something differs, the files are kept.
"""
import collections
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import lightgbm as lgb
import numpy as np
import xgboost as xgb

ROOT = pathlib.Path(__file__).resolve().parent.parent
ROWS = 300
# The largest difference allowed, as a part of the value. Everything else must be equal to the last bit.
# These are the limits in the README. Do not loosen them to get a pass.
CLOSE = {
    "binary:logistic": 1e-6, "reg:logistic": 1e-6, "count:poisson": 1e-6, "reg:gamma": 1e-6, "reg:tweedie": 1e-6,
    "binary": 4e-15, "cross_entropy": 4e-15, "poisson": 1e-15, "gamma": 1e-15, "tweedie": 1e-15,
}
XGB = ["reg:squarederror", "reg:absoluteerror", "reg:quantileerror", "band",
       "binary:logistic", "reg:logistic", "count:poisson", "reg:gamma", "reg:tweedie"]
LGB = ["regression", "regression_l1", "huber", "fair", "quantile", "mape",
       "binary", "cross_entropy", "poisson", "gamma", "tweedie"]


def data(rng, n, width):
    """Columns of very different sizes, some rounded, some full of zeros or holes."""
    x = rng.normal(size=(n, width)) * 10 ** rng.uniform(-3, 3, width)
    for c in range(width):
        kind = rng.integers(4)
        if kind == 0:
            x[:, c] = np.round(x[:, c])
        if kind == 1:
            x[rng.random(n) < 0.3, c] = 0
        if rng.random() < 0.6:
            x[rng.random(n) < 0.15, c] = np.nan
    return x, np.nansum(np.tanh(x), axis=1) + rng.normal(size=n) * 0.3


def with_categories(rng, x, y, rows):
    """Turns some columns into categories, in half of the models. The rows also get values that are none."""
    columns = [c for c in range(x.shape[1]) if rng.random() < 0.5] if rng.random() < 0.5 else []
    for c in columns:
        many = int(rng.choice([2, 5, 24, 70, 300]))
        for table in (x, rows):
            holes = np.isnan(table[:, c])
            table[:, c] = rng.integers(0, many, len(table))
            table[holes, c] = np.nan
        y = y + 3 * rng.normal(size=many)[np.nan_to_num(x[:, c]).astype(int)]
        for odd in (-0.5, -1, 0.9, many - 0.5, many, 31, 32, 1e9, 16777215, 16777216, 3e9, -3e9, np.nan):
            rows[rng.integers(ROWS), c] = odd
    return columns, y


def label(rng, objective, y):
    if objective in ("binary:logistic", "reg:logistic", "binary", "cross_entropy"):
        return (y > np.median(y)).astype(float)
    if objective in ("count:poisson", "poisson"):
        return np.round(np.abs(y) * 3)
    if objective in ("reg:gamma", "reg:tweedie", "gamma", "tweedie"):
        return np.abs(y) * 10 + 0.1
    return y * 10 ** rng.uniform(-2, 4)


def with_xgboost(rng, stem, seed):
    width = int(rng.integers(1, 12))
    x, y = data(rng, 600, width)
    rows, _ = data(rng, ROWS, width)
    categories, y = with_categories(rng, x, y, rows)
    objective = str(rng.choice(XGB))
    params = {"objective": objective, "nthread": 1, "tree_method": str(rng.choice(["hist", "exact", "approx"])),
              "max_depth": int(rng.integers(0, 9)), "eta": float(rng.uniform(0.05, 0.9)), "seed": seed,
              "subsample": float(rng.uniform(0.5, 1)), "min_child_weight": float(rng.uniform(0, 5))}
    if objective in ("band", "reg:quantileerror"):
        params["objective"] = "reg:quantileerror"
        params["quantile_alpha"] = [0.1, 0.5, 0.9] if objective == "band" else float(rng.uniform(0.05, 0.95))
    if params["tree_method"] == "exact" and (categories or params["objective"] in ("reg:quantileerror", "reg:absoluteerror")):
        params["tree_method"] = "hist"
    if categories:
        params["max_cat_to_onehot"] = int(rng.choice([1, 10, 1000]))
        params["max_cat_threshold"] = int(rng.choice([2, 64]))
    if params["tree_method"] == "exact":
        params["max_depth"] = params["max_depth"] or 6
    else:
        params["grow_policy"] = str(rng.choice(["depthwise", "lossguide"]))
        params["max_leaves"] = int(rng.integers(0, 40))
    if objective == "reg:squarederror" and rng.random() < 0.3:
        params["base_score"] = float(rng.normal() * 100)
    kinds = {"feature_types": ["c" if c in categories else "q" for c in range(width)], "enable_categorical": True}
    m = xgb.train(params, xgb.DMatrix(x, label(rng, objective, y), **kinds), int(rng.integers(1, 60)))
    path = stem.with_suffix(".json")
    m.save_model(path)
    for tree in json.loads(path.read_text())["learner"]["gradient_booster"]["model"]["trees"]:
        for column, split, left, kind in zip(tree["split_indices"], tree["split_conditions"], tree["left_children"], tree["split_type"]):
            if left >= 0 and kind == 0 and rng.random() < 0.3:
                rows[rng.integers(ROWS), column] = np.float32(split)
    ask = xgb.DMatrix(rows.astype("f4"), **kinds)
    want = m.predict(ask).astype("f8").ravel()
    why = None if objective == "band" else m.predict(ask, pred_contribs=True, approx_contribs=True).astype("f8").ravel()
    return path, objective, rows, want, why


def with_lightgbm(rng, stem, seed):
    width = int(rng.integers(1, 12))
    x, y = data(rng, 600, width)
    rows, _ = data(rng, ROWS, width)
    categories, y = with_categories(rng, x, y, rows)
    objective = str(rng.choice(LGB))
    params = {"objective": objective, "boosting": str(rng.choice(["gbdt", "gbdt", "dart", "rf"])),
              "verbose": -1, "num_threads": 1, "seed": seed, "num_leaves": int(rng.integers(2, 64)), "learning_rate": float(rng.uniform(0.05, 0.5)),
              "min_data_in_leaf": int(rng.integers(1, 30)), "max_bin": int(rng.integers(5, 255)),
              "zero_as_missing": bool(rng.random() < 0.3), "use_missing": bool(rng.random() < 0.85),
              "extra_trees": bool(rng.random() < 0.2), "feature_fraction": float(rng.uniform(0.4, 1)),
              "bagging_freq": 1, "bagging_fraction": 0.7}
    if objective == "regression":
        params["reg_sqrt"] = bool(rng.random() < 0.3)
    if objective == "binary":
        params["sigmoid"] = float(rng.uniform(0.5, 2))
    if categories:
        params.update(min_data_per_group=int(rng.integers(1, 30)), cat_smooth=float(rng.uniform(0, 10)),
                      max_cat_to_onehot=int(rng.choice([1, 4, 100])), max_cat_threshold=int(rng.choice([4, 32])))
    m = lgb.train(params, lgb.Dataset(x, label(rng, objective, y), categorical_feature=categories), int(rng.integers(1, 60)))
    path = stem.with_suffix(".txt")
    m.save_model(path)
    columns, limits = [], []
    for line in path.read_text().splitlines():
        key, _, value = line.partition("=")
        if key == "split_feature":
            columns = value.split()
        if key == "threshold":
            limits = [float(t) for t in value.split()]
        if key == "decision_type":
            for column, t, kind in zip(columns, limits, value.split()):
                if int(kind) % 2 == 0 and rng.random() < 0.3:  # the threshold, or one of its neighbours
                    rows[rng.integers(ROWS), int(column)] = np.nextafter(t, rng.choice([-np.inf, t, np.inf]))
    for odd in (np.inf, -np.inf, -0.0, 1e-36, -1e-36, 1.0000001e-35, 1e300):
        rows[rng.integers(ROWS), rng.integers(width)] = odd
    return path, objective, rows, m.predict(rows), None


def splits_on_categories(path):
    text = path.read_text()
    return bool(re.search(r'"split_type":\[[0,]*1' if path.suffix == ".json" else "\ncat_threshold=", text))


def compare(objective, want, why, got):
    """The largest difference, and what is wrong or None."""
    n = len(want)
    parts = [("row by row", got[:n])]
    if objective != "band":
        parts.append(("all rows at once", got[n:2 * n]))
    worst = 0.0
    for what, have in parts:
        if have.shape != want.shape or not np.isfinite(have).all():
            return worst, f"{what}: answers are missing"
        off = np.zeros(n)
        other = have != want
        off[other] = np.abs(have - want)[other] / np.maximum(np.abs(want), np.finfo(float).tiny)[other]
        worst = max(worst, off.max())
        if off.max() > CLOSE.get(objective, 0.0):
            return worst, f"{what}: row {off.argmax()} is {have[off.argmax()]!r} and not {want[off.argmax()]!r}"
    if why is not None and not np.array_equal(got[2 * n:], why):
        return worst, "explain differs"
    return worst, None


def main():
    models = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="transilvania-sweep-"))
    subprocess.run(["blood", "build", "--release", "transilvania_examples.answers.main", "-o", tmp / "answers"],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    asked = []
    for i in range(models):
        for name, train in (("xgb", with_xgboost), ("lgb", with_lightgbm)):
            rng = np.random.default_rng([seed, i, name == "lgb"])
            path, objective, rows, want, why = train(rng, tmp / f"{name}{i}", i)
            rows.astype("<f8").tofile(path.with_suffix(".rows"))
            asked.append((path, objective, want, why))
    said = {}
    for i in range(0, len(asked), 500):
        p = subprocess.run([tmp / "answers", *(a[0] for a in asked[i:i + 500])], check=True, stdout=subprocess.PIPE, text=True)
        said.update(line.split(" ", 1) for line in p.stdout.splitlines())
    table = collections.defaultdict(lambda: [0, 0, 0.0])
    wrong = 0
    for path, objective, want, why in asked:
        what = said.get(str(path), "no answer")
        worst, problem = 0.0, what
        if what == "answered":
            worst, problem = compare(objective, want, why, np.fromfile(path.with_suffix(".answers"), "<f8"))
        line = table[path.name[:3], objective]
        line[0] += 1
        line[1] += splits_on_categories(path)
        line[2] = max(line[2], worst)
        if problem:
            wrong += 1
            print(f"WRONG {path} ({objective}): {problem}")
    print(f"{'library':8}{'objective':20}{'models':>7}{'categories':>12}  largest difference")
    for (library, objective), (count, mixed, worst) in sorted(table.items()):
        print(f"{library:8}{objective:20}{count:7}{mixed:12}  {f'{worst:.1e}' if worst else 'none'}")
    print(f"{len(asked)} models with {ROWS} rows each, seed {seed}: {wrong or 'none'} wrong")
    if wrong:
        sys.exit(f"The files are in {tmp}")
    shutil.rmtree(tmp)


main()
