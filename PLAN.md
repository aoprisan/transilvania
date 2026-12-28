# Plan

One milestone at a time. Stop after each and show the results.

## M1. XGBoost regression, probability and count (done)

`load_xgboost`, `predict`, `margin`. Tests against XGBoost 3.5.0 and damaged files, and a demo.

## M2. LightGBM (done)

`load_lightgbm` for the text file that `save_model` writes. Look up the format in LightGBM's source, do not guess it. Mind these, each with a fixture:
- `x <= threshold` goes left, not `<`.
- Thresholds and sums are `f64`. Decide how `Forest` holds both, and write the decision down.
- `decision_type` packs the missing-value rule: none, zero or NaN.
- `average_output` for random forests.

## M3. Quantiles

A band instead of one number: P10, P50 and P90, from three models or from one `reg:quantileerror` model with several outputs. Check that the band never crosses, and decide with me what happens if it does.

## M4. Why this number?

`explain(row)`: how much each column moved the forecast. Start with XGBoost's `pred_contribs` and `approx_contribs=True`, which is simple, and compare with it. Exact SHAP only if I ask for it.

## M5. Speed

A fair comparison with XGBoost: one row and 10,000 rows, one thread each. Then try a tighter node layout and several rows at a time. Keep a change only if `just speed` shows it.

## M6. Release 0.1.0

Changelog, tag, and a check that `blood pkg add` works from an empty project.

## Later, maybe

Older XGBoost versions, categories, classes, `.ubj`, scikit-learn forests, a build for the browser.
