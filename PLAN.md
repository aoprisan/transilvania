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

## M3. Quantiles (done)

A band instead of one number: P10, P50 and P90, from three models or from one `reg:quantileerror` model with several outputs. Check that the band never crosses, and decide with me what happens if it does.

Decided: three separate models can cross, and then `predict` fails with `Crossed` and the three values. Sorting them would always give a band, but hide that the models contradict each other. The caller has the values and can still sort them.

## M4. Why this number? (done, for XGBoost)

`explain(row)`: how much each column moved the forecast. Start with XGBoost's `pred_contribs` and `approx_contribs=True`, which is simple, and compare with it. Exact SHAP only if I ask for it.

Decided: LightGBM models stay without `explain`, because LightGBM has no such method to compare with.

## M5. Speed (done)

A fair comparison with XGBoost: one row and 10,000 rows, one thread each. Then try a tighter node layout and several rows at a time. Keep a change only if `just speed` shows it.

Kept, each measured against the version before it:
- A node of 16 bytes with the right child next to the left one: 12 to 19% quicker.
- Steps without branches, eight trees side by side for one row: the forest of 500 trees takes about half the time.
- `predict_rows`, 64 rows at a time: twice as quick with 1,500 trees, no gain with 40.

Dropped: eight trees side by side with branches (slower), and a list of start positions for each lane (slowed down single rows). Not tried: SIMD gathers, which Blood 0.0.25 does not have, and threads.

## M6. Release 0.1.0 (done)

Changelog, tag, and a check that `blood pkg add` works from an empty project.

The check passed with a local tag, and from GitHub with a commit in place of the tag and `caps: []`.

## M7. Categories (done, in 0.2.0)

Splits on categories for XGBoost and LightGBM, `explain` and bands included.

Decided: a model that was trained on a pandas category of numbers is refused if pandas numbered them differently, because hour 7 would be taken for hour 8. Names can be looked up with `categories`.

Tried and dropped: a step without branches for categories. It was slower than the simple one.

## M8. Release 0.2.0 (done)

Categories, documentation, and this decision: an XGBoost file with rounds after the best one is refused. `XGBRegressor.predict` leaves them out and `Booster.predict` does not, so either choice would be wrong for somebody.

## M9. Real data (done, not released)

`just real` trains models on real electricity demand and compares them on a year they have not seen. All were right.

It changed one decision. Three separate models crossed in 8.5% of the rows of 2014 and in 44% of the rows with gaps, so `Crossed` is not rare. `predict` still fails, so that nobody misses it, and `predict_sorted` always gives a band. Sorting is not the default, because it made the middle forecast worse for rows with gaps.

## Later, maybe

Older XGBoost versions, classes, `.ubj`, scikit-learn forests, a build for the browser.
