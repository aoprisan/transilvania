# transilvania

Runs decision-tree models that were trained elsewhere. Pure Blood, `caps: []`.

## Toolchain

- Blood is pinned to 0.0.25 in `workspace.blood`. Do not bump it as a side effect of other work.
- Blood is newer than your training data. Never guess syntax or APIs: use `blood guide TOPIC`, and grep `~/.blood/toolchains/v0.0.25/share/skill/std.sig`.
- Run `just ci` after every edit. No FFI and no `unsafe`.

## Files

- `lib.blood`: `Forest`, the walk, and what happens to the sum.
- `xgboost.blood`: reads and checks XGBoost's JSON.
- `fixtures/`: models and XGBoost's own answers, made by `tools/fixtures.py`. Never edit them by hand.
- `examples/`: `tomorrow` (the demo) and `speed`.

## Rules

- **Better no forecast than a wrong one.** Anything not understood is refused by name. Never ignore a field that changes the result.
- **XGBoost is the judge.** A new objective or format comes with a fixture that the original library made and answered.
- **Do not loosen a tolerance to make a test pass.** Regression is equal to the last bit: `f32`, base first, then the trees in file order.
- **A model file is untrusted input.** Loading may fail but never trap, and a loaded forest always finishes its walk: `plant` visits every node at most once.
- `x < split` goes left. NaN goes where the model says.
- A model format becomes a `Forest`. The walk knows nothing about formats.
- Say what was measured, on which machine. No speed claims against XGBoost without a fair setup: same rows, same threads, release build.
- Commit per milestone. Do not push or tag without asking.
