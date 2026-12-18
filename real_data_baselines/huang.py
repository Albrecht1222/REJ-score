"""Huang's held-out negative log likelihood for kernels on vector-valued nodes."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist

from Ablation_Study.syn_s2_common import positive_median

FloatArray = NDArray[np.float64]
CV_LIKELIHOOD = "Huang's CV likelihood"
WIDTH_FACTOR = 6
ALPHA = 0.1
GAMMA = 0.001
REL_TOL = 1e-10


def tolerance(first: float, second: float) -> float:
    return REL_TOL * max(1., abs(first), abs(second))


class GramBlocks(NamedTuple):
    tt: FloatArray
    tv: FloatArray
    vv: FloatArray


class CVLikelihoodBlock(NamedTuple):
    gram: GramBlocks
    width: float | None


class GaussianKernel:
    """One node, one training-only width; each row is a single observation."""

    def __init__(self, train: FloatArray) -> None:
        self.train = train
        self.width = None
        if not np.all(train == train[0]):
            q = positive_median(pdist(train, metric="sqeuclidean"))
            self.width = float(WIDTH_FACTOR * np.sqrt(q / 2))
        self.tt = self._kernel(train, train)

    def _kernel(self, left: FloatArray, right: FloatArray) -> FloatArray:
        if self.width is None:
            return np.ones((len(left), len(right)))
        divisor = 2 * self.train.shape[1] * self.width**2
        return np.exp(-cdist(left, right, metric="sqeuclidean") / divisor)

    def block(self, validation: FloatArray) -> CVLikelihoodBlock:
        gram = GramBlocks(self.tt, self._kernel(self.train, validation),
                          self._kernel(validation, validation))
        return CVLikelihoodBlock(gram, self.width)


def _symmetric(matrix: FloatArray) -> FloatArray:
    return (matrix + matrix.T) * 0.5


def center_training(tt: FloatArray) -> FloatArray:
    mean = tt.mean(axis=0)
    return _symmetric(tt - mean[:, None] - mean + mean.mean())


def center_validation(gram: GramBlocks) -> tuple[FloatArray, FloatArray]:
    training_mean = gram.tt.mean(axis=0)
    validation_mean = gram.tv.mean(axis=0)
    grand_mean = training_mean.mean()
    return (
        gram.tv - training_mean[:, None] - validation_mean + grand_mean,
        _symmetric(gram.vv - validation_mean[:, None] - validation_mean + grand_mean),
    )


def center_gram(gram: GramBlocks) -> GramBlocks:
    return GramBlocks(center_training(gram.tt), *center_validation(gram))


def parent_gram(blocks: tuple[CVLikelihoodBlock, ...]) -> GramBlocks | None:
    if not blocks:
        return None
    raw = blocks[0].gram
    for block in blocks[1:]:
        raw = GramBlocks(*(left * right for left, right in zip(raw, block.gram)))
    return center_gram(raw)


class LikelihoodFit:
    """Reusable training factors for one response and parent set."""

    def __init__(self, response_tt: FloatArray, parent_tt: FloatArray | None) -> None:
        n = len(response_tt)
        self.ytt = response_tt
        self.c = n * ALPHA**2 / GAMMA
        self.parent_factor = None
        if parent_tt is None:
            b = response_tt / (n * GAMMA)
        else:
            ptt = _symmetric(parent_tt)
            ptt[np.diag_indices(n)] += n * ALPHA
            self.parent_factor = cho_factor(ptt, lower=True)
            q_ytt = cho_solve(self.parent_factor, response_tt)
            b = self.c * _symmetric(cho_solve(self.parent_factor, q_ytt.T))
        b[np.diag_indices(n)] += 1
        self.b_factor = cho_factor(b, lower=True)
        self.log_det = 2 * np.log(np.diag(self.b_factor[0])).sum()

    def loss(self, ytv: FloatArray, yvv: FloatArray, parent_tv: FloatArray | None) -> float:
        n, m = ytv.shape
        if self.parent_factor is None:
            # The centered parent kernel is zero at a root.
            d = ytv / (n * ALPHA)
            t0 = float(np.trace(yvv))
        else:
            if parent_tv is None:
                raise ValueError("Missing validation kernel for nonempty parent set")
            z = cho_solve(self.parent_factor, parent_tv)
            ytt_z = self.ytt @ z
            d = cho_solve(self.parent_factor, ytv - ytt_z)
            t0 = float(np.trace(yvv) - 2 * np.sum(ytv * z) + np.sum(z * ytt_z))
        trace_term = t0 - self.c * np.sum(d * cho_solve(self.b_factor, d))
        loss = 0.5 * (m**2 * np.log(2 * np.pi) + m / 2 * self.log_det + trace_term / GAMMA)
        if not np.isfinite(loss):
            raise ValueError(f"{CV_LIKELIHOOD} fold loss is nonfinite")
        return float(loss)


def cv_likelihood_loss(response: GramBlocks, parents: GramBlocks | None) -> float:
    fit = LikelihoodFit(response.tt, None if parents is None else parents.tt)
    return fit.loss(response.tv, response.vv, None if parents is None else parents.tv)
