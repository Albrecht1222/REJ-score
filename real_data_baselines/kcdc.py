"""Uncentered Gaussian kernels and regularized conditional mean embedding norms."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

FloatArray = NDArray[np.float64]
Factor = tuple[FloatArray, bool]

ETA = 1e-3
NEGATIVE_TOL = 1e-12
SCORE_TOL = 1e-12


def gaussian_kernel(left: FloatArray, right: FloatArray, sigma: float) -> FloatArray:
    return np.exp(-cdist(left, right, metric="sqeuclidean") / (2 * sigma**2))


def parent_factor(gram: FloatArray) -> Factor:
    n = len(gram)
    return cho_factor(gram + n * ETA * np.eye(n), lower=True)


def coefficients(factor: Factor, train_to_test: FloatArray) -> FloatArray:
    return cho_solve(factor, train_to_test)


def embedding_norms(weights: FloatArray, child_gram: FloatArray) -> FloatArray:
    """Preserve invalid query positions for the caller's failure diagnostics."""
    squared = np.sum(weights * (child_gram @ weights), axis=0)
    valid = np.isfinite(squared) & (squared >= -NEGATIVE_TOL)
    return np.sqrt(np.where(valid, np.maximum(squared, 0.), np.nan))
