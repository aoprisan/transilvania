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
| `just versus` | Measures the speed against XGBoost | Python, `xgboost`, Clang |

For regression, "compares" means equal to the last bit. The library that trained the model is the judge, so if it has a bug, the same bug is right here too.

## Adding an objective or a format

1. Find out in the source of the library what it does. Do not guess from the documentation.
2. Add a model to `tools/fixtures.py`, so that the library itself gives the answers.
3. Add the objective to `link_of` or `lightgbm_link`, or write a new reader that ends in `plant`.
4. Add it to `tools/sweep.py`, and run `just ci`, `just sweep` and `just fuzz`.
