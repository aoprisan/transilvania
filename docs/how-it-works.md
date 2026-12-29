# How it works

For those who want to change the code, or to know why they should trust it. The rules for changes are in [CLAUDE.md](../CLAUDE.md).

## The way of a file

```text
XGBoost's JSON  --> xgboost.blood  --+
                                     +--> plant.blood --> Forest --> predict
LightGBM's text --> lightgbm.blood --+
```

1. **Read.** Each format has its own reader. It turns away everything that it does not know, and produces the same simple nodes.
2. **Plant.** `plant` copies a tree from the root on and visits each node at most once. A loop in the file therefore cannot become an endless walk, and every column and child is checked before it is ever used.
3. **Walk.** The walk knows nothing about formats. It needs no checks for damaged trees, because there are none left.

## One walk for two libraries

| | XGBoost | LightGBM | Here |
|---|---|---|---|
| Goes left | `x < split` | `x <= split` | `x < split`; for LightGBM, `split` becomes the next larger number |
| Category in the set | right | left | right; for LightGBM, the children are swapped |
| Category -0.5 | none | 0 | as the library does it |
| Rows and sums | `f32` | `f64` | as the library does it |

The order of additions matters for the last bit, so the leaves are added in the order of the file.

## Fast

- A node has 16 bytes, so four fit into a cache line. The right child always follows the left one.
- A step has no branches, because a processor guesses half of them wrong. Splits on categories are the exception: there it was slower without.
- Eight walks run side by side. While one waits for memory, the others go on.

[The README](../README.md#how-fast-is-it) has the measurements.

## How it is checked

| Command | What it does | Needs |
|---|---|---|
| `just ci` | Compares with answers that XGBoost and LightGBM gave (`fixtures/`), and refuses damaged files | Blood |
| `just sweep` | Trains 2,000 random models and compares every answer with the library | Python, `xgboost`, `lightgbm` |
| `just fuzz` | Damages model files 20,000 times; none may trap or hang | Python |
| `just docs` | Runs the examples in these pages, and looks for missing functions, missing errors and dead links | Python; more with `xgboost`, `lightgbm`, `pandas` |
| `just compare` | Compares [your own model](guide.md#compare-your-own-model) on your own rows | Python, `pandas`, the library |
| `just real` | Compares models trained on [real electricity demand](#on-real-data) | Python, `xgboost`, `lightgbm`, `pandas`, git |
| `just versus` | Measures the speed against XGBoost | Python, `xgboost`, Clang |

For regression, "compares" means equal to the last bit. The library that trained the model is the judge, so if it has a bug, the same bug is right here too.

### On real data

`just real` trains ten models on half-hourly electricity demand in five Australian states, with temperature and public holidays. The data is from the Australian Energy Market Operator, by way of [tsibbledata](https://github.com/tidyverts/tsibbledata). It is downloaded and not part of this repository. The models learn from 2010 to 2013. The comparison uses all of 2014, and the 2,155 rows of all years that have gaps.

With XGBoost 3.5.0 and LightGBM 4.7.0 on Linux x86-64, no forecast was wrong. Regression, quantiles and `explain` (5,000 rows for each XGBoost model that has it) were equal to the last bit.

Three LightGBM models, one for each quantile, often contradicted each other. This is what `predict_sorted` does to the quantile loss at each level, where less is better:

| Rows | Cross | P10 | P50 | P90 |
|---|---|---|---|---|
| 2014 | 8.5% | -0.6% | -0.9% | -2.2% |
| With gaps | 44.1% | 0.0% | +17.7% | -21.7% |

So sorting can make the middle forecast worse where the models are far apart. This is one dataset and one way to train; yours will differ.

## Adding an objective or a format

1. Find out in the source of the library what it does. Do not guess from the documentation.
2. Add a model to `tools/fixtures.py`, so that the library itself gives the answers.
3. Add the objective to `link_of` or `lightgbm_link`, or write a new reader that ends in `plant`.
4. Add it to `tools/sweep.py`, and run `just ci`, `just sweep` and `just fuzz`.
