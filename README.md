# transilvania

Runs forests of decision trees in Blood: train with XGBoost or LightGBM in Python, forecast without Python.

**Experimental.** Blood is early pre-alpha, and so is this. Do not let it control real equipment.

The name: *trans silvam*, Latin for "beyond the forest".

## Use it

It needs Blood 0.0.25. In your project:

```sh
blood pkg add github:aoprisan/transilvania@v0.1.0
```

In Python, once:

```python
model.save_model("load.json")
```

In Blood:

```blood
let forest = transilvania.load_xgboost(std.sys.Fs.read("load.json")?)?
let mw = forest.predict([hour, weekday, temperature, std.f32.NAN])?
```

For LightGBM it is `model.save_model("load.txt")` and `transilvania.load_lightgbm`. LightGBM works in `f64`; if your model was trained on `f64`, use `predict_f64` with a row of `f64`. A row rounded to `f32` can land on the other side of a threshold.

`std.f32.NAN` is a missing value. The columns come in the order of the training data; `forest.names()` lists them.

`just demo` prints a load forecast for 24 hours, from a model trained on made-up data.

### Categories

A model can split on categories, such as weekdays or stations. A row holds the **number** of a category, as the model knows it: 0 for the first one, then 1, and so on. A category that the model does not know goes where the library sends it.

If you train on plain numbers, those are the numbers. If you train on a pandas `DataFrame` with category columns, pandas numbers them, by default in the order of the alphabet: `fri` is 0 and `mon` is 1. An XGBoost model remembers that, so `forest.categories(0)` lists the categories of column 0 in their order. A LightGBM file does not say which column a list belongs to; look at its last line, `pandas_categorical`.

This goes wrong most easily when the categories are numbers themselves: if pandas has the hours 1 to 24 as categories, the model has 0 for hour 1. Such a file is refused with `Codes`. Train on plain numbers instead, and name the column in `feature_types` (XGBoost, `"c"`) or `categorical_feature` (LightGBM).

### A band instead of one number

```blood
let band = transilvania.load_xgboost_band(raw)?.predict(row)?
// band.low, band.mid, band.high
```

There are two ways to get one:

- **One XGBoost model** with `reg:quantileerror` and three rising values for `quantile_alpha`, such as `[0.1, 0.5, 0.9]`. XGBoost 3.5 sorts the three answers for a row, and so does this. Such a band never crosses.
- **Three models**, one for each quantile, from either library: `transilvania.band_of(low, mid, high)`. They were trained on their own and can contradict each other. For such a row `predict` fails with `Crossed`, which holds the three values.

### Why this number?

```blood
let why = forest.explain(row)?
// why.base, and why.columns: how much each column moved the forecast
```

`just why` shows it. The numbers are the same, to the last bit, as XGBoost's `pred_contribs=True, approx_contribs=True`. This is the simple method and not SHAP: it favours splits near the leaves. It explains the sum before it becomes a probability or a count. LightGBM has no such method to compare with, so for its models `explain` fails with `NoReasons`.

## How exact is it?

The tests compare 250 rows per model with what XGBoost 3.5.0 itself says, missing values included. For LightGBM 4.7.0 there are also rows that hit every threshold exactly.

| Library | Objective | Difference |
|---|---|---|
| XGBoost | `reg:squarederror`, `reg:absoluteerror`, `reg:quantileerror` | none, to the last bit (`squarederror` and `quantileerror` are tested) |
| XGBoost | `binary:logistic`, `reg:logistic` | at most one part in a million (`binary` is tested) |
| XGBoost | `count:poisson`, `reg:gamma`, `reg:tweedie` | at most one part in a million (`poisson` is tested) |
| LightGBM | `regression`, `regression_l1`, `huber`, `fair`, `quantile`, `mape` | none, to the last bit (`regression` and `quantile` are tested, `regression` also with `reg_sqrt`, `dart` and `rf`) |
| LightGBM | `binary`, `cross_entropy` | about 4e-15 of the value at most (`binary` is tested) |
| LightGBM | `poisson`, `gamma`, `tweedie` | at most 1e-15 of the value (`poisson` is tested) |

Splits on categories are tested for both libraries, and are just as exact.

`just sweep` looks further: it trains 2,000 small random models, asks both libraries, and compares every answer, those of `explain` and of the bands included. `just fuzz` damages the model files in `fixtures/` 20,000 times and checks that none of them traps. Both take a number and a seed, such as `just sweep 500 7`.

## How fast is it?

Nanoseconds per row, one thread, measured on a virtual machine with an Intel Xeon at 2.10 GHz (Linux, 4 vCPUs). XGBoost 3.5.0 is called through its C interface, so Python does not slow it down. Both get the same models and the same 10,000 random rows, and both sums agree.

| Forest | XGBoost, row by row | `predict` | XGBoost, all rows at once | `predict_rows` |
|---|---|---|---|---|
| 40 trees, depth 4 | 12,500 | 370 | 290 | 430 |
| 500 trees, depth 6 | 35,200 | 7,500 | 7,800 | 7,400 |
| 1,500 trees, depth 8 | 427,000 | 71,700 | 35,500 | 36,300 |
| 40 trees, 6 of 20 columns are categories | 16,200 | 950 | 1,200 | 1,100 |
| 500 trees, 6 of 20 columns are categories | 84,800 | 31,900 | 20,800 | 23,100 |

One row at a time, XGBoost spends much of its time on preparing the call. For many rows at once it is quicker on a small forest, and the two are about level on larger ones. These are single runs on a shared machine, and the same measurement moved by up to a quarter between runs. More threads were not tried. `just versus` repeats it, `just speed` measures without XGBoost.

`predict_rows` takes many rows, one after another, in one flat list. It pays off when the forest no longer fits in the processor's cache; for a small forest it is no quicker than `predict`.

## Limits

- **Only XGBoost's JSON and LightGBM's text format `v4`.** Not `.ubj`.
- **One output per row, or a band of three quantiles.** No classes, no several targets, no trees with several values in a leaf (`multi_output_tree`).
- **No linear trees**, no `gblinear`, and no XGBoost model trained with dropout (`dart`, `rate_drop`).
- **Every tree in the file counts.** After early stopping, cut the model first: `model[: model.best_iteration + 1].save_model(..)`. LightGBM's `save_model` does that by itself.
- **It cannot train.** For that there is [bloodboost](https://github.com/vixhal-baraiya/blood-boost), which has a file format of its own.

What is not supported is refused when the model loads, with a reason. A broken or hostile file fails too and does not trap.

The package needs no files, no clock and no network: `caps: []`.

## Licence

[MIT](LICENSE)
