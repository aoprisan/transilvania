"""The largest difference allowed for each objective, as a part of the value. An objective that is not
here must be equal to the last bit. These are the limits in the README. Do not loosen them to get a pass."""

CLOSE = {
    "binary:logistic": 1e-6, "reg:logistic": 1e-6, "count:poisson": 1e-6, "reg:gamma": 1e-6, "reg:tweedie": 1e-6,
    "binary": 4e-15, "cross_entropy": 4e-15, "poisson": 1e-15, "gamma": 1e-15, "tweedie": 1e-15,
}
