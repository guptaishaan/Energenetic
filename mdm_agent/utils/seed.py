"""Seed management for reproducible results."""

import numpy as np
from sklearn.utils import check_random_state


def set_global_seed(seed: int = 42) -> None:
    """Set global seeds for numpy and scikit-learn for reproducibility."""
    np.random.seed(seed)
    check_random_state(seed) 