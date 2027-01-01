# Changelog

## 0.3.4 (2027-01-01)

For Blood 0.0.30. The library is the same as in 0.3.3.

## 0.3.3 (2026-12-30)

- For Blood 0.0.28. The library is the same.

## 0.3.2 (2026-12-30)

- For Blood 0.0.27. The library is the same.

## 0.3.1 (2026-12-29)

- For Blood 0.0.26. The library is the same.

## 0.3.0 (2026-12-29)

- `BandForest.predict_sorted` and `predict_sorted_f64` always give a band. Where three separate models contradict each other, they put the values in order, and `predict` still fails with `Crossed`.
- `just real` trains models on real electricity demand and compares them.
- `just compare MODEL ROWS.csv` compares your own model in Python and in Blood.
- `just docs` runs the examples in the documentation, also in CI.

## 0.2.0 (2026-12-28)

- Splits on categories, for XGBoost and LightGBM. Before, such models were refused.
- **Changed:** an XGBoost file with rounds after the best one is refused with the new `Refused.Rounds`. Version 0.1.0 loaded it and used all rounds, so its forecasts differed from `XGBRegressor.predict`. Cut the model before you save it.
- `Forest.categories` and `BandForest.categories` list the categories of a column, if an XGBoost file has them.
- **Changed:** a model that was trained on a pandas category of numbers is refused with the new `Refused.Codes` if pandas numbered them differently. Version 0.1.0 loaded such a file if no tree split on a category.
- Documentation in `docs/`.
- `just sweep` compares random models with XGBoost and LightGBM, and `just fuzz` loads damaged files. CI runs `fuzz`.

## 0.1.0 (2026-12-28)

The first version, for Blood 0.0.25.

- Loads XGBoost's JSON (`load_xgboost`) and LightGBM's text format `v4` (`load_lightgbm`): regression, probability and count, one output per row.
- `predict` and `margin` for one row, `predict_rows` for many, each for `f32` and `f64`.
- Quantile bands from one XGBoost model (`load_xgboost_band`) or from three models (`band_of`). Three models that contradict each other fail with `Crossed`.
- `explain` for XGBoost models: how much each column moved a forecast.
- What it does not understand is refused with a reason when the model loads.

Tested against XGBoost 3.5.0 and LightGBM 4.7.0. See the README for how exact it is, how fast, and what it cannot do.
