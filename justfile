export PATH := env_var('HOME') + "/.blood/bin:" + env_var('PATH')

default: ci

# Install the pinned compiler
setup:
    curl -fsSLo /tmp/blood-install.sh https://raw.githubusercontent.com/anomalyco/blood/v0.0.25/tools/install/install.sh
    sh /tmp/blood-install.sh --version 0.0.25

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

# Train the test models again (needs Python with xgboost, lightgbm and numpy)
fixtures:
    python3 tools/fixtures.py

ci: fetch check test
