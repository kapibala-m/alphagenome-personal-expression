"""The NB15 correlation rule shared by training and the benchmark comparison."""

import numpy as np


BEST_VALIDATION_FILE = "best_validation.json"


def nb15_pearson(observed, predicted):
    """Return the raw r and the score that contributes to the NB15 mean."""
    if np.ptp(observed) < 1e-12:
        return np.nan, np.nan
    if np.ptp(predicted) < 1e-12:
        return np.nan, 0.0
    pearson = float(np.corrcoef(observed, predicted)[0, 1])
    return pearson, pearson
