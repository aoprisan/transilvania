# Errors

A model that is not understood completely is refused when it loads. No forecast is better than a wrong one. So a new model can be refused although the old one worked: load it once before you put it into use.

## `Refused`: the file does not load

In a text, `"$why"` gives the name and the details, such as `Refused.Objective { name: rank:ndcg }`.

| Reason | What it means | What to do |
|---|---|---|
| `Json { at, expected }` | Not XGBoost's JSON; `at` is the byte. Often a `.ubj` file with another name, or a file that is cut off. | Save it with a name that ends in `.json`. |
| `Text { line, expected }` | Not LightGBM's text. | Check that it is a complete file from `save_model`, and not one from XGBoost. |
| `Version { name }` | A LightGBM format other than `v4`. | Load the model with LightGBM 4 and save it again. |
| `Unknown { name }` | A LightGBM file has a line that this package does not know. It could change the forecast. | Please report it, with the LightGBM version. |
| `Booster { name }` | `gblinear`, or an XGBoost model trained with dropout. | Train with `gbtree` and without `rate_drop`. |
| `Objective { name }` | An objective that is not supported. The name is empty if a LightGBM model has its own. | Choose one from the [table](../README.md#how-exact-is-it). |
| `Rounds { best, saved }` | See [below](#rounds). | Cut the model before you save it. |
| `Outputs` | Several classes, targets or quantiles. | For three quantiles use `load_xgboost_band`. Otherwise train one model for each output. |
| `Linear { tree }` | LightGBM's `linear_tree`. | Train without it. |
| `Categorical { tree }` | The categories of a split make no sense, or all sets together need more than 256 MB. | Save the file again, or use fewer categories. |
| `Codes { column }` | See [below](#codes). | Train on plain numbers. |
| `Broken { tree }` | The nodes do not form a tree. | The file is damaged. Save it again. |
| `Number { name }` | A number is missing or makes no sense. | The file is damaged. Save it again. |

### `Codes`

The categories of a column are numbers, but the model has other numbers for them. With the hours 1 to 24 as a pandas category, the model has 0 for hour 1. A row with 7 would silently get the forecast for hour 8.

Train on plain numbers, and [mark the column as a category](training.md#categories). Or let the categories count from 0 without gaps, so that both are the same.

### `Rounds`

XGBoost stopped early: the best result came after `best` rounds, but the file has all `saved` rounds. In Python, `XGBRegressor.predict` leaves out the later ones and `Booster.predict` does not, so the two give different forecasts.

[Cut the model](training.md#early-stopping) to the best round, or remove the note about it if you want all of them.

## When asking for a forecast

### `Width`

`Width { want, got }`: the row has `got` values, and the model needs `want`. For `predict_rows`, `got` is what is left over for the last row.

### `Crossed`

`Crossed { low, mid, high }`: three separate models contradict each other for this row, for example with a low forecast above the middle one. The values are as the models gave them.

Expect this. With three LightGBM models trained on [real electricity demand](how-it-works.md#on-real-data), one row in twelve crossed, and almost half of the rows with missing values. If you want a band for every row, let the library sort the three values:

```blood
let band = forest.predict_sorted(row)?
```

You then no longer see that the models disagreed. Before you rely on it, count how often `predict` fails and by how much: large gaps say that something is wrong with the models, and there sorting [can make the middle forecast worse](how-it-works.md#on-real-data). `predict_sorted` is not in version 0.2.0.

One XGBoost model with three levels never gives this.

### `Mismatch`

`band_of` got three models with different columns, or with the same columns in another order.

### `NoReasons`

`explain` works only for XGBoost, and only if the file has usable weights (`sum_hessian`). Forecasts are not affected.
