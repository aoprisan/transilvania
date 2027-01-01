export PATH := env_var('HOME') + "/.blood/bin:" + env_var('PATH')

default: ci

# Install the pinned compiler
setup:
    curl -fsSLo /tmp/blood-install.sh https://raw.githubusercontent.com/anomalyco/blood/v0.0.30/tools/install/install.sh
    sh /tmp/blood-install.sh --version 0.0.30

fetch:
    blood pkg fetch

check:
    blood check --all-errors

test *args:
    blood test {{args}}

lint:
    blood lint

# Tomorrow's load, hour by hour
demo:
    blood run transilvania_examples.tomorrow.main

# Why the forecast for one evening is what it is
why:
    blood run transilvania_examples.why.main

# Nanoseconds for one forecast: one row at a time, and 10,000 rows at once
speed:
    blood run --release transilvania_examples.speed.main

# The same rows and models through XGBoost and this, one thread each (needs Python with xgboost and numpy)
versus:
    python3 tools/versus.py

# Your own model and rows, in Python and in Blood: `just compare MODEL ROWS.csv` (needs Python with pandas and xgboost or lightgbm)
compare model rows:
    python3 tools/compare.py {{quote(model)}} {{quote(rows)}}

# Run the examples in docs/ (needs Python, and uses xgboost, lightgbm and pandas if they are there)
docs:
    python3 tools/docs.py

# 2,000 random models against XGBoost and LightGBM: `just sweep MODELS SEED` (needs Python with xgboost, lightgbm and numpy)
sweep *args:
    python3 tools/sweep.py {{args}}

# Models trained on real electricity demand, compared on a year they have not seen (needs git and Python with xgboost, lightgbm and pandas)
real:
    python3 tools/real.py

# 20,000 damaged model files, none of which may trap: `just fuzz FILES SEED` (needs Python)
fuzz *args:
    python3 tools/fuzz.py {{args}}

# Train the test models again (needs Python with xgboost, lightgbm and numpy)
fixtures:
    python3 tools/fixtures.py

ci: fetch check test
