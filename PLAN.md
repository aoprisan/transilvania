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

## M3. Quantiles (done, one decision open)

A band instead of one number: P10, P50 and P90, from three models or from one `reg:quantileerror` model with several outputs. Check that the band never crosses, and decide with me what happens if it does.

Open: three separate models can cross. For now `predict` fails with `Crossed` and the three values, because no forecast is better than a wrong one. The alternative is to sort them, as XGBoost does within one model.

## M4. Why this number? (done, for XGBoost)

`explain(row)`: how much each column moved the forecast. Start with XGBoost's `pred_contribs` and `approx_contribs=True`, which is simple, and compare with it. Exact SHAP only if I ask for it.

## M5. Speed (done)

A fair comparison with XGBoost: one row and 10,000 rows, one thread each. Then try a tighter node layout and several rows at a time. Keep a change only if `just speed` shows it.

Kept, each measured against the version before it:
- A node of 16 bytes with the right child next to the left one: 12 to 19% quicker.
- Steps without branches, eight trees side by side for one row: the forest of 500 trees takes about half the time.
- `predict_rows`, 64 rows at a time: twice as quick with 1,500 trees, no gain with 40.

Dropped: eight trees side by side with branches (slower), and a list of start positions for each lane (slowed down single rows). Not tried: SIMD gathers, which Blood 0.0.25 does not have, and threads.

## M6. Release 0.1.0 (ready, tag missing)

Changelog, tag, and a check that `blood pkg add` works from an empty project.

The check passed with a local tag, and from GitHub with a commit in place of the tag and `caps: []`. Left to do: put the date in `CHANGELOG.md`, then tag `v0.1.0` and push the tag. Until then the `blood pkg add` line in the README does not work.

## Later, maybe

Older XGBoost versions, categories, classes, `.ubj`, scikit-learn forests, a build for the browser.
