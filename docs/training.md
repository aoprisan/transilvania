# Training: what to do in Python

The forecast is only right if the file holds the model that you mean. Tested with XGBoost 3.5.0 and LightGBM 4.7.0. Other versions may write other files.

## Saving

| You have | Save it with | Load it with |
|---|---|---|
| `xgb.train(..)` | `model.save_model("m.json")` | `load_xgboost` |
| `XGBRegressor`, `XGBClassifier` | `model.save_model("m.json")` | `load_xgboost` |
| `lgb.train(..)` | `model.save_model("m.txt")` | `load_lightgbm` |
| `LGBMRegressor`, `LGBMClassifier` | `model.booster_.save_model("m.txt")` | `load_lightgbm` |

A classifier must have two classes. The forecast is the probability of the second one, like `predict_proba(x)[:, 1]`.

## Early stopping

**XGBoost saves every round, also those after the best one.** `XGBRegressor.predict` uses only the rounds up to the best, `Booster.predict` uses all. So it is not clear which forecast you want, and the file is refused with [`Rounds`](errors.md#rounds). Cut the model before you save it:

```python
# After xgb.train(.., early_stopping_rounds=..)
model[: model.best_iteration + 1].save_model("m.json")

# After XGBRegressor(early_stopping_rounds=..).fit(..)
model.get_booster()[: model.best_iteration + 1].save_model("m.json")
```

If you do want all rounds, take the note about the best one out of the file:

```python
booster = model.get_booster()  # or the model itself after xgb.train
booster.set_attr(best_iteration=None)
booster.save_model("m.json")
```

Version 0.1.0 does not check this. It loads such a file and uses all rounds.

LightGBM's `save_model` leaves out the later rounds by itself.

## `f32` or `f64`

XGBoost rounds every value to `f32`. Use `predict`.

LightGBM compares in `f64`. If you trained on `f64`, which is what numpy and pandas use by default, use `predict_f64`. Otherwise a value next to a threshold can land on the other side.

## Missing values

NaN is a missing value, in training and in a row: `std.f32.NAN` or `std.f64.NAN`. If you train with another marker, such as `missing=-999` in XGBoost, write NaN in the rows for Blood. LightGBM's `zero_as_missing` is in the file and works by itself.

## Categories

A row holds the *number* of a category. The simplest way is to train on numbers that you choose yourself, and to name the column:

```python
# x is a table of numbers. Column 0 holds 0 for Monday, 1 for Tuesday, and so on.
xgb.DMatrix(x, y, feature_types=["c", "q"], enable_categorical=True)  # c: category, q: quantity
lgb.Dataset(x, y, categorical_feature=[0])
```

If you train on a pandas `DataFrame` with category columns, pandas chooses the numbers, by default in the order of the alphabet: `fri` is 0, `mon` is 1.

- **XGBoost** writes the names into the file, and [`forest.categories`](api.md#names-and-categories) gives them back in their order.
- **LightGBM** writes the lists into the last line of the file, `pandas_categorical`, but not which columns they belong to. Print them in Python: `list(table["weekday"].cat.categories)`.
- **Categories that are numbers** are a trap. With the hours 1 to 24, pandas makes hour 1 number 0. A row with 7 for seven o'clock would get the forecast for eight. Such a file is refused with [`Codes`](errors.md#codes).

A number that the model has never seen is not an error. It goes where the library sends it.

## Quantiles

For a low, a middle and a high forecast, train one XGBoost model with three rising levels, and load it with `load_xgboost_band`:

```python
xgb.train({"objective": "reg:quantileerror", "quantile_alpha": [0.1, 0.5, 0.9]}, data, 100).save_model("band.json")
```

Or train one model for each level, with either library, and put them together with `band_of`. Separate models can contradict each other; see [`Crossed`](errors.md#crossed). A single XGBoost model does not have this problem.

## What cannot be loaded

- Several classes or targets, and ranking.
- `gblinear`, LightGBM's `linear_tree`, and XGBoost models that were trained with dropout (`rate_drop`). LightGBM's `dart` works.
- Objectives that are not in the [table in the README](../README.md#how-exact-is-it).
- XGBoost's `.ubj` files. Load them in Python and save them again as `.json`.
- LightGBM models with an objective of your own. The file does not say what it was. XGBoost saves such a model as plain regression, so this gives the bare sum of the leaves, like XGBoost itself after loading.
