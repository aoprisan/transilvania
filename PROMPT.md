Read CLAUDE.md, PLAN.md and README.md, then all `.blood` files and `tools/fixtures.py`. This is transilvania: decision-tree models in Blood, without Python. M1 works.

1. Run `just ci` and `just demo`, and show me the summary lines. If something fails, fix that before anything else.
2. Review M1 with fresh eyes. Look for a model that loads but gives a different answer than XGBoost: compare the fields we ignore with XGBoost's source. For each real problem make a fixture that fails first, then the fix.
3. Show me how `Forest` will hold LightGBM's `f64` thresholds, in ten lines or fewer. Then build M2 and stop.

Never guess a Blood API or a file format: look it up. Do not say that something was tested unless you ran it.
