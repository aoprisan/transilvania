#!/usr/bin/env python3
"""Runs the examples in docs/ with the code as it is now, and looks for gaps and dead links.

    python3 tools/docs.py

Needs nothing but Blood and Python. If xgboost, lightgbm and pandas are there, the Python examples run
too, and the guide has to give the same forecasts in Blood as in Python.
"""
import importlib.util
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
PYTHON = all(importlib.util.find_spec(m) for m in ("xgboost", "lightgbm", "pandas"))
problems = []

NEEDS = """needs { std.sys.Fs } fails { std.sys.IoError, std.Malformed, transilvania.Refused, transilvania.Width,
    transilvania.NoReasons, transilvania.Crossed, transilvania.Mismatch }"""

# The examples in api.md and errors.md, each with what it needs around it. A new example needs a place here.
SNIPPETS = """
namespace transilvania_examples.docs

{number_of}

priv fn read(name: str) -> Vec<u8> {needs} {{ std.sys.Fs.read("fixtures/$name")? }}

priv fn one_forest() {needs} {{
    let forest = transilvania.load_xgboost(read("load.json")?)?
    {predict}
    {rows}
    assert many.len() == 2 && many[0] == one
    let row: Vec<f32> = [18.0, 0.0, -10.0, std.f32.NAN]
    {explain}
    let sum = why.base
    for c in why.columns {{ sum += c }}
    assert std.f32.abs(sum - forest.margin(row)?) < 0.01
}}

priv fn a_band() {needs} {{
    let raw = read("band.json")?
    let row: Vec<f32> = [18.0, 0.0, -10.0, std.f32.NAN]
    {band}
    assert band.low <= band.mid && band.mid <= band.high
}}

priv fn sorted(forest: transilvania.BandForest, row: [f32]) -> transilvania.Band {needs} {{
    {crossed}
    band
}}

priv fn all_orders() {needs} {{
    let names = ["lgb_p10.txt", "lgb_p50.txt", "lgb_p90.txt"]
    for order in [[0u64, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {{
        let low = transilvania.load_lightgbm(read(names[order[0]])?)?
        let mid = transilvania.load_lightgbm(read(names[order[1]])?)?
        let high = transilvania.load_lightgbm(read(names[order[2]])?)?
        let band = sorted(transilvania.band_of(move low, move mid, move high)?, [18.0, 0.0, -10.0, 0.5])?
        assert band.low < band.mid && band.mid < band.high
    }}
}}

test "the examples in docs" {{
    provide {{ std.sys.SystemFs }} {{
        one_forest()?
        a_band()?
        all_orders()?
        let named = transilvania.load_xgboost(read("named.json")?)?
        assert number_of(named, 0, "mon") == .Some(1.0) && number_of(named, 0, "x") is .None
    }}
}}
"""

# What the Python examples in training.md take for granted.
BEFORE = """
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
r = np.random.default_rng(0)
x = np.c_[r.integers(0, 7, 900), r.normal(size=900)]
y = 3 * (x[:, 0] > 4) + x[:, 1] + r.normal(size=900)
data = xgb.DMatrix(x, y)
def trained():
    return xgb.train({}, xgb.DMatrix(x[:500], y[:500]), 99, [(xgb.DMatrix(x[500:], y[500:]), "v")], early_stopping_rounds=4, verbose_eval=False)
def fitted():
    return xgb.XGBRegressor(n_estimators=99, early_stopping_rounds=4).fit(x[:500], y[:500], eval_set=[(x[500:], y[500:])], verbose=False)
"""


def blocks(name, language):
    return re.findall(rf"^```{language}\n(.*?)^```", (ROOT / "docs" / name).read_text(), re.S | re.M)


def expect(name, language, count):
    found = blocks(name, language)
    if len(found) != count:
        sys.exit(f"docs/{name} has {len(found)} examples in {language} and tools/docs.py knows {count}: add the new one there")
    return found


def run(command, folder):
    p = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    if p.returncode:
        problems.append(f"{' '.join(map(str, command))}\n{(p.stdout + p.stderr)[-1500:]}")
    return p.stdout


def small_model():
    """One split on the third column, for the guide where there is no XGBoost."""
    tree = {"left_children": [1, -1, -1], "right_children": [2, -1, -1], "split_indices": [2, 0, 0], "split_conditions": [5, 10, 20],
            "default_left": [0, 0, 0], "split_type": [0, 0, 0], "sum_hessian": [4, 3, 1]}
    param = {"base_score": "[0E0]", "num_class": "0", "num_feature": "3", "num_target": "1"}
    return json.dumps({"learner": {"gradient_booster": {"name": "gbtree", "model": {"trees": [tree]}},
                                   "learner_model_param": param, "objective": {"name": "reg:squarederror"}}})


def check_guide(copy):
    train, = expect("guide.md", "python", 1)
    program, = expect("guide.md", "blood", 1)
    member = copy / "forecast"
    member.mkdir()
    (member / "main.blood").write_text(program)
    (member / "package.blood").write_text('Package {\n    name: "forecast"\n    entry: "forecast.main"\n'
                                          '    deps: [Dep { name: "transilvania", source: .Path { path: ".." }, caps: [] }]\n}\n')
    space = copy / "workspace.blood"
    space.write_text(space.read_text().replace('"examples"', '"examples", "forecast"'))
    if PYTHON:
        (copy / "train.py").write_text(train)
        want = [float(v) for v in run([sys.executable, "train.py"], copy).strip(" []\n").split()]
    else:
        (copy / "load.json").write_text(small_model())
        want = [10.0, 20.0]
    got = [float(v) for v in run(["blood", "run", "forecast.main"], copy).split()]
    # Python prints a few digits less.
    if len(got) != 2 or len(want) != 2 or any(abs(a - b) > 1e-3 for a, b in zip(got, want)):
        problems.append(f"The guide gives {got} in Blood and not {want}")


def check_snippets(copy):
    predict, rows, number_of, band, explain = expect("api.md", "blood", 5)
    crossed, = expect("errors.md", "blood", 1)
    (copy / "examples" / "docs_tests.blood").write_text(SNIPPETS.format(
        needs=NEEDS, predict=predict, rows=rows, number_of=number_of, band=band, explain=explain, crossed=crossed))
    package = copy / "examples" / "package.blood"
    package.write_text(package.read_text().replace("    deps:", "    test_caps: [.Fs]\n    deps:"))
    run(["blood", "check", "--all-errors"], copy)
    run(["blood", "test", "-k", "the examples in docs"], copy)


def check_python(copy):
    cut, every, categories, quantiles = expect("training.md", "python", 4)
    after_train, after_fit = cut.split("\n\n")
    for code in (f"model = trained()\n{after_train}", f"model = fitted()\n{after_fit}", f"model = fitted()\n{every}", categories, quantiles):
        run([sys.executable, "-c", BEFORE + code], copy)


def check_gaps():
    """Every public function, every error and the version have to be in the docs."""
    code = "\n".join(p.read_text() for p in ROOT.glob("*.blood") if not p.name.endswith("_tests.blood"))
    api, errors = (ROOT / "docs/api.md").read_text(), (ROOT / "docs/errors.md").read_text()
    for name in sorted(set(re.findall(r"^pub fn (?:\w+\.)?(\w+)", code, re.M))):
        if not re.search(rf"\b{name}\b", api):
            problems.append(f"docs/api.md does not mention {name}")
    refused = re.search(r"^pub enum Refused \{(.*?)^\}", code, re.S | re.M)[1]
    for name in re.findall(r"^    ([A-Z]\w*)", refused, re.M):
        if f"| `{name}" not in errors:
            problems.append(f"docs/errors.md does not explain Refused.{name}")
    version = re.search(r'version: "(.*?)"', (ROOT / "package.blood").read_text())[1]
    for path in DOCS:
        for other in re.findall(r"transilvania@v([\d.]+)", path.read_text()):
            if other != version:
                problems.append(f"{path.name} installs {other}, but package.blood says {version}")


def check_links():
    def places(path):
        return [re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.*)", path.read_text(), re.M)]
    for path in DOCS:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if link.startswith("http"):
                continue
            file, _, place = link.partition("#")
            target = path.parent / file if file else path
            if not target.exists() or place and place not in places(target):
                problems.append(f"{path.name} has a dead link: {link}")


def main():
    check_gaps()
    check_links()
    with tempfile.TemporaryDirectory(prefix="transilvania-docs-") as tmp:
        copy = pathlib.Path(tmp) / "copy"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", ".blood", ".real"))
        check_guide(copy)
        check_snippets(copy)
        if PYTHON:
            check_python(copy)
    for p in problems:
        print(f"WRONG {p}")
    if problems:
        sys.exit(1)
    print("docs: all right" if PYTHON else "docs: all right, without the examples in Python")


main()
