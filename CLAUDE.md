# transilvania

Runs decision-tree models that were trained elsewhere. Pure Blood, `caps: []`.

## Toolchain

- Blood is pinned to 0.0.30 in `workspace.blood`. Do not bump it as a side effect of other work.
- Blood is newer than your training data. Never guess syntax or APIs: use `blood guide TOPIC`, and grep `~/.blood/toolchains/v0.0.30/share/skill/std.sig`.
- Run `just ci` after every edit. After a change to loading or to the walk, also `just sweep` and `just fuzz`. No FFI and no `unsafe`.

## Files

- `lib.blood`: `Forest`, the walk, and what happens to the sum.
- `plant.blood`: checks a tree and copies it into the forest, whatever its format.
- `xgboost.blood`, `lightgbm.blood`: read and check a file, and turn it into `Raw` nodes for `plant`.
- `band.blood`: three forests for one row, for quantiles.
- `explain.blood`: how much each column moved a forecast.
- `refused.blood`: every reason to refuse a file.
- `tools/versus.py`, `tools/versus.c`: the comparison with XGBoost, `just versus`.
- `tools/sweep.py`: random models against both libraries, `just sweep`. `tools/fuzz.py`: damaged files, `just fuzz`.
- `tools/real.py`: models trained on real electricity demand, `just real`. The data stays out of the repository.
- `tools/compare.py`: a user's own model and rows, `just compare`. `tools/limits.py`: the differences that are allowed, one place for all tools.
- `fixtures/`: models and the answers of XGBoost and LightGBM, made by `tools/fixtures.py`. Never edit them by hand.
- `docs/`: for users. `docs/api.md` and `docs/errors.md` list every public function and error, so change them together with the code. `just docs` runs the examples and finds gaps. After a new example, tell `tools/docs.py`.
- `examples/`: `tomorrow` (the demo), `why`, `speed`, and `answers`, which `sweep`, `fuzz`, `compare` and `real` start, and `bands` for `real`.

## Rules

- **Better no forecast than a wrong one.** Anything not understood is refused by name. Never ignore a field that changes the result.
- **The library that trained the model is the judge.** A new objective or format comes with a fixture that the original library made and answered.
- **Do not loosen a tolerance to make a test pass.** Regression is equal to the last bit: base first, then the trees in file order.
- **A model file is untrusted input.** Loading may fail but never trap, and a loaded forest always finishes its walk: `plant` visits every node at most once.
- `x >= split` goes right. NaN goes where the model says. A `split` of NaN sends every number left.

## Categories

- `Forest.sets` holds the sets, and `split` of such a node says where its set starts. In the set goes right, as in XGBoost. LightGBM sends it left, so `lightgbm_raw` swaps the children.
- XGBoost knows no category below 0. LightGBM cuts off the fraction first, so -0.5 is 0.
- A row holds the number of a category. A file whose categories are numbers other than their own numbers is refused with `Codes`.
- `single` and `mixed` are known when the walk is compiled, so a forest without categories runs without the code for them.

## Early stopping

- An XGBoost file with rounds after `best_iteration` is refused with `Rounds`: `XGBRegressor.predict` and `Booster.predict` disagree about it.

## `f32` and `f64` in one `Forest`

- `Node.split` and `Forest.base` are `f64`. An `f32` fits into it unchanged, so XGBoost loses nothing.
- `Forest.single` is true for XGBoost: the row is rounded to `f32`, and sums and links are `f32`.
- LightGBM's `x <= t` becomes `x < next f64 after t` when it is loaded, so there is one walk.
- `predict` takes and gives `f32`, `predict_f64` takes and gives `f64`. Both work for both formats.

## The walk

- A `Node` is 16 bytes and its right child is `left + 1`. A leaf keeps its value in `split` and leads to itself, so a walk may take more steps than a tree is deep.
- A step has no branches, and eight walks run side by side. The sum is still added in file order.
- Change it only if `just speed` shows a gain, with runs of old and new taking turns: this kind of machine is noisy.

## More rules

- A model format becomes a `Forest`. The walk knows nothing about formats.
- Say what was measured, on which machine. No speed claims against XGBoost without a fair setup: same rows, same threads, release build.
- Commit per milestone. Do not push or tag without asking.
