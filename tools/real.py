#!/usr/bin/env python3
"""Trains models on real electricity demand and compares them with Blood on a year they have not seen.

    python3 tools/real.py

The data is half-hourly demand in five Australian states with temperature and public holidays, from the
Australian Energy Market Operator. It comes from github.com/tidyverts/tsibbledata at a fixed commit. The
first run downloads it into .real/, which git ignores. Needs xgboost, lightgbm, numpy and pandas.
"""
import concurrent.futures
import pathlib
import subprocess
import sys
import tempfile

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

import compare

ROOT = compare.ROOT
SOURCE, COMMIT = "https://github.com/tidyverts/tsibbledata", "b0aac10158b87a317dbf31288a74651d5190a9d4"
STATES = ["NSW", "QLD", "SA", "TAS", "VIC"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
NUMBERS = ["period", "month", "holiday", "temp", "temp_day", "load_1d", "load_7d", "load_week"]
TEXTS = {"state": STATES, "weekday": DAYS}
COLUMNS = NUMBERS + list(TEXTS)
LEVELS = [0.1, 0.5, 0.9]


def download():
    folder = ROOT / ".real"

    def git(*args):
        return subprocess.run(["git", "-C", folder, *args], check=True, stdout=subprocess.PIPE, text=True).stdout.strip()
    if not (folder / ".git").exists():
        folder.mkdir(exist_ok=True)
        git("init", "-q")
    # Only this folder, and only this commit.
    git("sparse-checkout", "set", "data-raw/vic_elec")
    if subprocess.run(["git", "-C", folder, "cat-file", "-e", COMMIT], stderr=subprocess.DEVNULL).returncode:
        print(f"Downloading from {SOURCE}", flush=True)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", SOURCE, COMMIT)
        git("config", "remote.origin.url", SOURCE)
        git("config", "remote.origin.promisor", "true")
    git("checkout", "-q", COMMIT)
    return folder / "data-raw" / "vic_elec"


def table(raw):
    """One line for each half hour, with what was known a day before. The temperature is the measured one."""
    parts = []
    for state in STATES:
        folder = raw / f"{state}2015"
        t = pd.read_csv(folder / "demand.csv").merge(pd.read_csv(folder / "temperature.csv"), on=["Date", "Period"], how="left")
        t = t.sort_values(["Date", "Period"])
        # The shifts below count lines, so none may be missing.
        assert (np.diff(t.Date * 48 + t.Period) == 1).all(), state
        day = pd.Timestamp("1899-12-30") + pd.to_timedelta(t.Date, unit="D")
        holidays = pd.to_datetime(pd.read_csv(folder / "holidays.txt", header=None)[0], format="%d/%m/%Y")
        load = t.OperationalLessIndustrial
        parts.append(pd.DataFrame({
            "state": STATES.index(state), "weekday": day.dt.weekday, "day": day, "period": t.Period, "month": day.dt.month,
            "holiday": day.isin(holidays).astype(int), "temp": t.Temp, "temp_day": t.Temp.shift(1).rolling(48).mean(),
            "load_1d": load.shift(48), "load_7d": load.shift(336), "load_week": load.shift(48).rolling(336).mean(), "load": load}))
    return pd.concat(parts, ignore_index=True)


def named(t):
    """As people give it to XGBoost: a table with text for states and days."""
    out = t[COLUMNS].copy()
    for column, names in TEXTS.items():
        out[column] = pd.Categorical.from_codes(t[column], names)
    return out


def train(out, past, check):
    """Every kind of model that people would make from this table. Gives the name of each file."""
    limit = past.groupby("state").load.quantile(0.95)
    peak, peak_check = ((t.load > t.state.map(limit)).astype(int) for t in (past, check))
    x, x_check = named(past), named(check)

    def with_xgboost(name, columns=COLUMNS, y=past.load, y_check=check.load, kind=xgb.XGBRegressor, **more):
        m = kind(n_estimators=400, max_depth=8, learning_rate=0.1, early_stopping_rounds=20, enable_categorical=True, n_jobs=2, random_state=0, **more)
        m.fit(x[columns], y, eval_set=[(x_check[columns], y_check)], verbose=False)
        m.get_booster()[: m.best_iteration + 1].save_model(out / f"{name}.json")
        if name == "xgb_numbers":
            m.save_model(out / "xgb_not_cut.json")
        return f"{name}.json"

    def with_lightgbm(name, y=past.load, y_check=check.load, rounds=400, categories=tuple(TEXTS), **more):
        param = {"num_leaves": 127, "learning_rate": 0.1, "num_threads": 2, "deterministic": True, "verbose": -1, "seed": 0, **more}
        a = lgb.Dataset(past[COLUMNS], y, categorical_feature=list(categories))
        b = lgb.Dataset(check[COLUMNS], y_check, reference=a)
        lgb.train(param, a, rounds, [b], callbacks=[lgb.early_stopping(20, verbose=False)]).save_model(out / f"{name}.txt")
        return f"{name}.txt"

    # The two libraries side by side, with two threads each.
    def first():
        return [with_xgboost("xgb_numbers", NUMBERS), with_xgboost("xgb_categories"),
                with_xgboost("xgb_peak", y=peak, y_check=peak_check, kind=xgb.XGBClassifier),
                with_xgboost("xgb_band", objective="reg:quantileerror", quantile_alpha=LEVELS)]

    def second():
        return [with_lightgbm("lgb_numbers", categories=()), with_lightgbm("lgb_categories"),
                with_lightgbm("lgb_peak", peak, peak_check, objective="binary"),
                *(with_lightgbm(n, objective="quantile", alpha=a, rounds=150) for n, a in zip(("low", "mid", "high"), LEVELS))]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        both = [pool.submit(first), pool.submit(second)]
        return [name for f in both for name in f.result()]


def judge(answers, path, rows):
    """One line about a model, and whether all is well."""
    model = compare.XGBoost(path) if path.suffix == ".json" else compare.LightGBM(path)
    mine = rows[model.names].to_numpy("f8")
    said = compare.ask_blood(answers, path, mine)
    python = model.predict(mine)
    off, wrong = compare.differences(python, said[:python.size].reshape(python.shape), model.objective)
    line = f"{path.name}: {len(mine)} rows, {len(wrong) or 'none'} wrong, largest difference {off.max():.1e}"
    fine = not len(wrong)
    if path.suffix == ".json" and python.ndim == 1:
        # After one row at a time and all rows at once come the reasons.
        some, width = 5000, len(model.names) + 1
        table = xgb.DMatrix(mine[:some].astype("f4"), feature_names=model.names, feature_types=model.model.feature_types, enable_categorical=True)
        why = model.model.predict(table, pred_contribs=True, approx_contribs=True).astype("f8")
        same = np.array_equal(why, said[2 * len(mine):].reshape(-1, width)[:some])
        line += f", explain {'equal' if same else 'WRONG'}"
        fine = fine and same
    return line, fine


def judge_band(out, rows, truth):
    """Three models that were trained on their own."""
    mine = rows[COLUMNS].to_numpy("f8")
    mine.astype("<f8").tofile(out / "band.rows")
    subprocess.run([compare.build("bands", out), out], check=True)
    said = np.fromfile(out / "band.answers", "<f8").reshape(-1, 7)
    python = np.stack([lgb.Booster(model_file=out / f"{n}.txt").predict(mine) for n in ("low", "mid", "high")], 1)
    crossed = (np.diff(python, axis=1) < 0).any(axis=1)
    fine = np.array_equal(said[:, 0], crossed) and np.array_equal(said[:, 1:4], python) and np.array_equal(said[:, 4:], np.sort(python, 1))

    def effect(name, part):
        """How often the models cross here, and what sorting does to the quantile loss of each level."""
        part = part & ~np.isnan(truth)

        def loss(band):
            off = truth[part, None] - band[part]
            return np.maximum(np.multiply(off, LEVELS), np.multiply(off, np.subtract(LEVELS, 1))).mean(axis=0)
        change = loss(said[:, 4:]) / loss(said[:, 1:4]) - 1
        return f"  {name}: {crossed[part].mean():.1%} cross, sorting changes the quantile loss by {', '.join(f'{c:+.1%}' for c in change)}"
    gaps = np.isnan(mine).any(axis=1)
    return "\n".join([f"three models: {'the same bands as Python' if fine else 'WRONG'}", effect("2014", ~gaps), effect("rows with gaps", gaps)]), fine


def main():
    t = table(download())
    year = t.day.dt.year
    known = t.load.notna()
    past, check, test = t[known & year.between(2010, 2012)], t[known & (year == 2013)], t[year == 2014]
    # The first days have no week before them, and three states miss a day. That is where the real gaps are.
    gaps = t[t[COLUMNS].isna().any(axis=1)]
    rows = pd.concat([test, gaps])
    print(f"{len(rows)} rows: {len(test)} of 2014, and {len(gaps)} with gaps", flush=True)
    bad = False
    with tempfile.TemporaryDirectory(prefix="transilvania-real-") as tmp:
        out = pathlib.Path(tmp)
        answers = compare.build("answers", out)
        names = train(out, past, check)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for line, fine in pool.map(lambda n: judge(answers, out / n, rows), names):
                print(line, flush=True)
                bad |= not fine
        line, fine = judge_band(out, rows, rows.load.to_numpy())
        print(line)
        bad |= not fine
        # The same model before it was cut.
        what = subprocess.run([answers, out / "xgb_not_cut.json"], check=True, stdout=subprocess.PIPE, text=True).stdout.split(" ", 1)[1].strip()
        print(f"xgb_not_cut.json: {what}")
        bad |= not what.startswith("refused Refused.Rounds")
    print("WRONG" if bad else "real: all right")
    sys.exit(bad)


main()
