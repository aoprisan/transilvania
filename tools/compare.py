#!/usr/bin/env python3
"""Asks Python and Blood for the same forecasts and shows every row where they differ. Nothing leaves
this machine.

    python3 tools/compare.py MODEL ROWS.csv

MODEL is a .json file from XGBoost or a .txt file from LightGBM, and needs that library. ROWS.csv has
one line for each row, below a line with the names of the columns. The columns are found by name if the
model has names, so their order does not matter and more columns do no harm. An empty cell is a missing
value.
"""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from limits import CLOSE

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHOWN = 10


class XGBoost:
    def __init__(self, path):
        import xgboost
        self.library = xgboost
        self.model = xgboost.Booster(model_file=path)
        learner = json.loads(path.read_text())["learner"]
        self.objective = learner["objective"]["name"]
        self.names = self.model.feature_names or []
        self.width = self.model.num_features()
        self.categories = []
        for column in learner["gradient_booster"].get("model", {}).get("cats", {}).get("enc", []):
            raw, ends = bytes(column.get("utf8_bytes", [])), column.get("offsets", [])
            self.categories.append([raw[a:b].decode() for a, b in zip(ends, ends[1:])])

    def predict(self, rows):
        kinds = self.model.feature_types
        table = self.library.DMatrix(rows.astype("f4"), feature_names=self.names or None, feature_types=kinds, enable_categorical=True)
        return self.model.predict(table).astype("f8")


class LightGBM:
    def __init__(self, path):
        import lightgbm
        self.model = lightgbm.Booster(model_file=path)
        lines = path.read_text().splitlines()
        self.objective = next((line[10:].split(" ")[0] for line in lines if line.startswith("objective=")), "")
        self.names = self.model.feature_name()
        self.width = self.model.num_feature()
        self.categories = []
        # These are the names that LightGBM gives if there are none.
        if self.names == [f"Column_{i}" for i in range(self.width)]:
            self.names = []

    def predict(self, rows):
        return self.model.predict(rows)


def rows_of(table, model):
    """The columns of the model in its order, as numbers."""
    if model.names:
        lost = [n for n in model.names if n not in table.columns]
        if lost:
            sys.exit(f"The CSV file has no column {', '.join(map(repr, lost))}. The model wants: {', '.join(model.names)}")
        more = [str(c) for c in table.columns if c not in model.names]
        if more:
            print(f"Not used by the model: {', '.join(more)}")
        table = table[model.names]
    elif len(table.columns) != model.width:
        sys.exit(f"The model has no names and wants {model.width} columns, but the CSV file has {len(table.columns)}")
    else:
        print(f"The model has no names, so the columns are taken in this order: {', '.join(map(str, table.columns))}")
    out = np.empty(table.shape)
    for i, name in enumerate(table.columns):
        cells = table[name]
        known = model.categories[i] if i < len(model.categories) else []
        if known:
            strange = sorted(set(cells.dropna()) - set(known))
            if strange:
                sys.exit(f"Column {name!r}: the model does not know the category {strange[0]!r}")
            cells = cells.map({c: k for k, c in enumerate(known)})
        try:
            out[:, i] = cells.replace({"True": "1", "False": "0"}).astype("f8")
        except ValueError:
            sys.exit(f"Column {name!r} holds text. Put in the numbers that the model has for it, see docs/training.md#categories")
    return out


def differences(python, blood, objective):
    """How far off each forecast is, as a part of it, and the rows that are further off than allowed."""
    differs = blood != python
    off = np.zeros(python.shape)
    off[differs] = np.abs(blood - python)[differs] / np.maximum(np.abs(python), np.finfo(float).tiny)[differs]
    # Written this way round, NaN counts as wrong.
    return off, np.flatnonzero(~(off <= CLOSE.get(objective, 0.0)).reshape(len(python), -1).all(axis=1))


def build(name, folder):
    """An example as a program. One at a time: a second `blood build` would stop the first."""
    subprocess.run(["blood", "build", "--release", f"transilvania_examples.{name}.main", "-o", folder / name],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    return folder / name


def ask_blood(answers, path, rows):
    with tempfile.TemporaryDirectory(prefix="transilvania-compare-") as tmp:
        tmp = pathlib.Path(tmp)
        model = tmp / f"model{path.suffix}"
        shutil.copy(path, model)
        rows.astype("<f8").tofile(tmp / "model.rows")
        said = subprocess.run([answers, model], check=True, stdout=subprocess.PIPE, text=True).stdout
        what = said.strip().removeprefix(f"{model} ")
        if what != "answered":
            sys.exit(f"Blood: {what}\nWhat this means: docs/errors.md")
        return np.fromfile(tmp / "model.answers", "<f8")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    path = pathlib.Path(sys.argv[1]).resolve()
    if path.suffix not in (".json", ".txt"):
        sys.exit("The model must be a .json file from XGBoost or a .txt file from LightGBM")
    # As text: pandas would take a category called NA for a missing value, and may round the last digit.
    table = pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False, na_values=[""])
    if table.empty:
        sys.exit("The CSV file has no rows")
    model = XGBoost(path) if path.suffix == ".json" else LightGBM(path)
    rows = rows_of(table, model)
    # First Blood: if it refuses the model, that is the answer.
    with tempfile.TemporaryDirectory(prefix="transilvania-compare-") as tmp:
        blood = ask_blood(build("answers", pathlib.Path(tmp)), path, rows)
    python = model.predict(rows)
    blood = blood[:python.size].reshape(python.shape)

    off, wrong = differences(python, blood, model.objective)
    limit = CLOSE.get(model.objective, 0.0)
    for i in wrong[:SHOWN]:
        print(f"Line {i + 2} of the CSV file: Python {python[i]!s}, Blood {blood[i]!s}, row {rows[i].tolist()}")
    if len(wrong) > SHOWN:
        print(f"and {len(wrong) - SHOWN} more")
    if path.suffix == ".txt":
        with np.errstate(over="ignore"):
            moved = int((model.predict(rows.astype("f4").astype("f8")) != python).sum())
        if moved:
            print(f"Use predict_f64 for this model: {moved} of {len(rows)} forecasts change if the rows are rounded to f32")
    print(f"{model.objective}, {len(rows)} rows: {len(wrong) or 'none'} wrong, largest difference {off.max():.1e}, allowed {limit:.0e}")
    sys.exit(1 if len(wrong) else 0)


if __name__ == "__main__":
    main()
