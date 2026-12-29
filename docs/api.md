# API

Everything is in the namespace `transilvania`. The package needs no files, clock or network: you read the file, it gets the bytes. In the examples, `raw` holds those bytes.

## Loading

| Function | Reads |
|---|---|
| `load_xgboost(raw: [u8]) -> Forest` | JSON from XGBoost, one output |
| `load_lightgbm(raw: [u8]) -> Forest` | text from LightGBM, format `v4`, one output |
| `load_xgboost_band(raw: [u8]) -> BandForest` | JSON from XGBoost, `reg:quantileerror` with three levels |

All three fail with [`Refused`](errors.md) and never trap, also not for a damaged file.

## Forecasting

| Function | Gives |
|---|---|
| `forest.predict(row: [f32]) -> f32` | the forecast: a value, a probability or a count |
| `forest.predict_rows(rows: [f32]) -> Vec<f32>` | the same for many rows |
| `forest.margin(row: [f32]) -> f32` | the sum of the leaves, before it becomes a probability or a count |

Each has a twin for `f64`: `predict_f64`, `predict_rows_f64` and `margin_f64`. [Which one to use](training.md#f32-or-f64) depends on the library, not on how exact you want to be. All fail with [`Width`](errors.md#width) if a row has the wrong length.

```blood
let one = forest.predict([18.0, 0.0, -10.0, std.f32.NAN])?
```

`predict_rows` takes the rows one after another in one flat list. The forecasts are the same as one by one. It is quicker only for a large forest.

```blood
let rows: Vec<f32> = [
    18.0, 0.0, -10.0, std.f32.NAN
    3.0, 6.0, 12.0, 0.5
]
let many = forest.predict_rows(rows)?
// many.len() is 2
```

For a random forest from LightGBM, `margin` is the sum and `predict` the mean.

## Names and categories

| Function | Gives |
|---|---|
| `forest.width() -> u64` | how many values a row must have |
| `forest.trees() -> u64` | how many trees there are |
| `forest.names() -> [str]` | the columns in order; empty if an XGBoost model was trained without names |
| `forest.categories(column: u64) -> [str]` | the categories of a column in the order of their numbers |

`categories` is empty for a column without categories, for LightGBM, and for a model that was not trained on a table with category columns.

```blood
/// The number that stands for a category in a row.
priv fn number_of(forest: transilvania.Forest, column: u64, name: str) -> Option<f32> {
    let all = forest.categories(column)
    for i in 0..all.len() { if all[i] == name { return .Some(i.to_f32()) } }
    .None
}
```

## Bands

```blood
let forest = transilvania.load_xgboost_band(raw)?
let band = forest.predict(row)?
// band.low <= band.mid <= band.high, all f64
```

`band_of(move low, move mid, move high) -> BandForest` makes a band from three forests. It fails with [`Mismatch`](errors.md#mismatch) if they do not have the same columns.

A `BandForest` has `predict`, `predict_f64`, `width`, `names` and `categories`. With three separate models, `predict` can fail with [`Crossed`](errors.md#crossed).

`predict_sorted` and `predict_sorted_f64` put the three values in order instead. They never fail with `Crossed`. If one of the values is NaN, all three are. They are not in version 0.2.0.

## Reasons

```blood
let why = forest.explain(row)?
// why.base: what the model says if it knows nothing about the row
// why.columns: how much each column moved that, in the order of names()
```

`base` and all of `columns` add up to `margin`, apart from rounding. For a probability or a count, that is the number before it is turned into one.

This is XGBoost's `approx_contribs=True` and not SHAP. It is quick, but favours splits near the leaves. Use it to see what moved a forecast, not to rank the columns of a model.

It fails with [`NoReasons`](errors.md#noreasons) for every LightGBM model.
