# transilvania

Runs forests of decision trees in Blood: train with XGBoost in Python, forecast without Python.

**Experimental.** Blood is early pre-alpha, and so is this. Do not let it control real equipment.

The name: *trans silvam*, Latin for "beyond the forest".

## Use it

In Python, once:

```python
model.save_model("load.json")
```

In Blood:

```blood
let forest = transilvania.load_xgboost(std.sys.Fs.read("load.json")?)?
let mw = forest.predict([hour, weekday, temperature, std.f32.NAN])?
```

`std.f32.NAN` is a missing value. The columns come in the order of the training data; `forest.names()` lists them.

`just demo` prints a load forecast for 24 hours, from a model trained on made-up data.

## How exact is it?

The tests compare 250 rows for each of four models with what XGBoost 3.5.0 itself says, missing values included.

| Objective | Difference |
|---|---|
| `reg:squarederror`, `reg:absoluteerror` | none, to the last bit (`squarederror` is tested) |
| `binary:logistic`, `reg:logistic` | at most one part in a million (`binary` is tested) |
| `count:poisson`, `reg:gamma`, `reg:tweedie` | at most one part in a million (`poisson` is tested) |

## Limits

- **Only XGBoost's JSON.** Not `.ubj`, not LightGBM yet.
- **One output per row.** No classes, no several targets, no several quantiles.
- **No splits on categories**, no `dart`, no `gblinear`.
- **Every tree in the file counts.** After early stopping, cut the model first: `model[: model.best_iteration + 1].save_model(..)`.
- **It cannot train.** For that there is [bloodboost](https://github.com/vixhal-baraiya/blood-boost), which has a file format of its own.

What is not supported is refused when the model loads, with a reason. A broken or hostile file fails too and does not trap.

The package needs no files, no clock and no network: `caps: []`.

## Licence

[MIT](LICENSE)
