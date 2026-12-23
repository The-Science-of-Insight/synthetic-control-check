"""Benchmark case for sc_exposure_check: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import synthetic_control_check as tool

SIZES = {"small": 20, "large": 80}


def make(n, rng):
    units, periods = n, 40
    y = rng.normal(0, 1, (units, periods)).cumsum(axis=1)
    x = rng.normal(0, 1, (units, 3))
    return lambda: tool.exposure_check(y, x, treated=0, t0=30)
