# Changelog

## Not released yet

- `just sweep` compares random models with XGBoost and LightGBM, and `just fuzz` loads damaged files. CI runs `fuzz`. The library is unchanged.

## 0.1.0 (2026-12-28)

The first version, for Blood 0.0.25.

- Loads XGBoost's JSON (`load_xgboost`) and LightGBM's text format `v4` (`load_lightgbm`): regression, probability and count, one output per row.
- `predict` and `margin` for one row, `predict_rows` for many, each for `f32` and `f64`.
- Quantile bands from one XGBoost model (`load_xgboost_band`) or from three models (`band_of`). Three models that contradict each other fail with `Crossed`.
- `explain` for XGBoost models: how much each column moved a forecast.
- What it does not understand is refused with a reason when the model loads.

Tested against XGBoost 3.5.0 and LightGBM 4.7.0. See the README for how exact it is, how fast, and what it cannot do.
