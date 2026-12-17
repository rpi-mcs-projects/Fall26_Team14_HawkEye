"""Estimate radar power from the two array formats in the HawkEye release.

Treat complex values as amplitudes and nonnegative real values as power.
"""

import numpy as np


# the dataset documentation does not specify a separate conversion for each format
def radar_power(raw):
    if np.iscomplexobj(raw):
        return np.abs(raw) ** 2
    if np.any(raw < 0):
        raise ValueError(
            "Unexpected negative real radar values; inspect representation."
        )
    return raw.astype(np.float64, copy=False)
