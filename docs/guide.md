# Guide: from Python to a forecast in Blood

This trains a small model in Python, loads it in Blood, and checks that both give the same forecast. You need Blood 0.0.25, and Python with `xgboost` and `numpy`.

## 1. Train and save

`train.py`:

```python
import numpy as np
import xgboost as xgb

names = ["hour", "weekday", "temperature"]
rng = np.random.default_rng(1)
x = np.c_[rng.integers(0, 24, 5000), rng.integers(0, 7, 5000), rng.normal(8, 9, 5000)].astype("f4")
load = 300 + 80 * np.sin((x[:, 0] - 6) / 24 * 2 * np.pi) - 40 * (x[:, 1] > 4) - 3 * x[:, 2]

model = xgb.train({"max_depth": 4, "eta": 0.2}, xgb.DMatrix(x, load, feature_names=names), 40)
model.save_model("load.json")

# Two rows to compare with later. A missing value is NaN.
check = np.array([[18, 0, -10], [3, 6, np.nan]], dtype="f4")
print(model.predict(xgb.DMatrix(check, feature_names=names)))
```

```sh
python3 train.py
```

The name must end in `.json`, or XGBoost writes its binary format. [Training](training.md) has the same for LightGBM, categories, quantiles and early stopping.

## 2. Make a project

```sh
blood new forecast
cd forecast
blood toolchain use 0.0.25
blood pkg add github:aoprisan/transilvania@v0.2.0
cp ../load.json .
```

## 3. Forecast

`main.blood`:

```blood
namespace forecast

@derive(Eq, Show) priv struct Fault { msg: str }

priv fn load(path: str) -> transilvania.Forest needs { std.sys.Fs } fails { Fault } {
    let raw = std.sys.Fs.read(path) catch { std.sys.IoError { kind, .. } => fail Fault { msg: "$path: ${kind.message()}" } }
    transilvania.load_xgboost(raw) catch { why => fail Fault { msg: "$path: $why" } }
}

priv fn run() needs { std.sys.Fs, std.sys.Stdio } fails { Fault } {
    let forest = load("load.json")?
    let rows: Vec<Vec<f32>> = [[18.0, 0.0, -10.0], [3.0, 6.0, std.f32.NAN]]
    for row in rows {
        let mw = forest.predict(row) catch {
            transilvania.Width { want, got } => fail Fault { msg: "the model wants $want values, not $got" }
        }
        std.sys.Stdio.write_out(std.bytes.of_str("$mw\n")) catch { std.sys.IoError { .. } => fail Fault { msg: "writing output" } }
    }
}

pub fn main() -> u8 {
    provide { std.sys.Host } {
        try { run()?; 0 } catch { Fault { msg } => { std.sys.Stdio.eprintln("error: $msg"); 1 } }
    }
}
```

```sh
blood run
```

It prints the same two numbers as Python. Python may round them for the screen; they are equal to the last bit.

## Before you rely on it

- **Compare your own model.** Take a few hundred real rows, ask Python and Blood, and compare. The tests here use made-up data.
- **Mind the order of the columns.** A row is a plain list, and nothing notices if two columns are swapped. `forest.names()` gives the order.
- **Load once.** Loading reads and checks the whole file. Afterwards the forest does not change, and a forecast needs no files, clock or network.
- **Decide what happens without a forecast.** A model that is not understood is [refused](errors.md), and that can happen when someone trains a new one.

Next: [every function](api.md).
