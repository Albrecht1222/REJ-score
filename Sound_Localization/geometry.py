"""Intrinsic S² operations with explicit cut-locus and mean diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import FloatArray

BASE = np.array([0., 0., 1.])
SIGNED_AXES = np.stack((np.eye(3), -np.eye(3)), axis=1).reshape(6, 3)
CUT_MARGIN = 1e-8
MEAN_MAX_ITER = 200
MEAN_GRADIENT_TOL = 1e-6
EUCLIDEAN_START_TOL = 1e-12
MEAN_OBJECTIVE_TOL = 1e-10
MEAN_SEPARATION_TOL = 1e-4
MEAN_BATCH_SIZE = 64
NEAR_ENDPOINT_DOT = .999999
UNIT_NORM_TOL = 1e-12
RESIDUAL_NORM_TOL = 1e-10


def distance(left: FloatArray, right: FloatArray) -> FloatArray:
    """Use the chord-plane sine and cosine, including near either endpoint."""
    return np.arctan2(np.linalg.norm(np.cross(left, right), axis=-1),
                      np.sum(left * right, axis=-1))


@dataclass(frozen=True)
class MeanResult:
    point: FloatArray | None
    gradient_norm: float | None
    failure: str | None = None


def _mean_gradient(
    means: FloatArray, points: FloatArray, weights: FloatArray,
) -> tuple[FloatArray, FloatArray, np.ndarray]:
    """Evaluate one half of the negative squared-distance gradient and the loss."""
    cosine = np.clip(means @ points.T, -1., 1.)
    sine = np.sqrt((1. - cosine) * (1. + cosine))
    rows, columns = np.nonzero(np.abs(cosine) > NEAR_ENDPOINT_DOT)
    cross = np.cross(means[rows], points[columns])
    sine[rows, columns] = np.linalg.norm(cross, axis=1)
    radii = np.arctan2(sine, cosine)
    undefined = ((sine == 0.) & (cosine < 0.) & (weights > 0.)).any(axis=1)

    weighted_lengths = np.divide(radii, sine, out=np.ones_like(sine), where=sine > 0.)
    weighted_lengths *= weights
    # Use the cross products directly near coincidences or antipodes, where
    # subtraction in the dot-product formula loses relative precision.
    close_terms = weighted_lengths[rows, columns].copy()
    weighted_lengths[rows, columns] = 0.
    gradient = weighted_lengths @ points - np.sum(
        weighted_lengths * cosine, axis=1, keepdims=True
    ) * means
    np.add.at(gradient, rows, close_terms[:, None] * np.cross(cross, means[rows]))
    return gradient, np.sum(weights * radii**2, axis=1), undefined


def _fit_mean_batch(points: FloatArray, weights: FloatArray) -> list[MeanResult]:
    euclidean = weights @ points
    norms = np.linalg.norm(euclidean, axis=1)
    usable = norms > EUCLIDEAN_START_TOL
    euclidean[usable] /= norms[usable, None]
    starts = np.column_stack((usable, np.ones((len(weights), 7), dtype=bool)))
    means = np.concatenate((
        euclidean[:, None, :], points[weights.argmax(axis=1), None, :],
        np.broadcast_to(SIGNED_AXES, (len(weights), *SIGNED_AXES.shape)),
    ), axis=1).reshape(-1, 3)
    gradients = np.full(len(means), np.nan)
    objectives = np.full(len(means), np.inf)
    active = np.flatnonzero(starts)
    owners = np.repeat(np.arange(len(weights)), starts.shape[1])
    for iteration in range(MEAN_MAX_ITER + 1):
        if not len(active):
            break
        gradient, loss, undefined = _mean_gradient(means[active], points, weights[owners[active]])
        residual = np.linalg.norm(gradient, axis=1)
        valid = (~undefined & np.isfinite(residual) & np.isfinite(loss)
                 & (np.abs(np.linalg.norm(means[active], axis=1) - 1.) <= UNIT_NORM_TOL))
        gradients[active[valid]] = residual[valid]
        converged = valid & (residual <= MEAN_GRADIENT_TOL)
        objectives[active[converged]] = loss[converged]
        if iteration == MEAN_MAX_ITER:
            break
        moving = valid & ~converged
        active = active[moving]
        steps = residual[moving, None]
        # The Hessian of d²/2 on the unit sphere is bounded above by the
        # identity away from the cut locus. A unit intrinsic gradient step
        # decreases the weighted objective without tuning a learning rate.
        updated = np.cos(steps) * means[active] + np.sinc(steps / np.pi) * gradient[moving]
        means[active] = updated / np.linalg.norm(updated, axis=1, keepdims=True)

    results = []
    for inds in np.arange(len(means)).reshape(starts.shape):
        losses = objectives[inds]
        if not np.isfinite(losses).any():
            norms = gradients[inds]
            residual = float(np.nanmin(norms)) if np.isfinite(norms).any() else None
            results.append(MeanResult(None, residual, "no usable Frechet stationary point"))
            continue
        tied = inds[losses - losses.min() <= MEAN_OBJECTIVE_TOL]
        left, right = np.triu_indices(len(tied), k=1)
        chosen = tied[0]
        residual = float(gradients[chosen])
        if np.any(distance(means[tied[left]], means[tied[right]]) > MEAN_SEPARATION_TOL):
            results.append(MeanResult(None, residual, "ambiguous Frechet mean"))
        else:
            results.append(MeanResult(means[chosen], residual))
    return results


def frechet_means(points: FloatArray, weights: FloatArray) -> list[MeanResult]:
    """Fit one mean per weight row, retaining failures at the query level."""
    points = np.asarray(points, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all()
            or np.any(np.abs(np.linalg.norm(points, axis=1) - 1.) > UNIT_NORM_TOL)):
        raise ValueError("Frechet training points must be finite and on S²")
    if weights.ndim != 2 or weights.shape[1] != len(points):
        raise ValueError("One weight per training point is required for each query")
    results = []
    for start in range(0, len(weights), MEAN_BATCH_SIZE):
        batch = weights[start:start + MEAN_BATCH_SIZE]
        sums = batch.sum(axis=1)
        valid = np.isfinite(sums) & (sums > 0.) & (batch >= 0.).all(axis=1)
        fitted = iter(_fit_mean_batch(points, batch[valid] / sums[valid, None]))
        results.extend(next(fitted) if flag else MeanResult(None, None, "invalid Frechet weights")
                       for flag in valid)
    return results


def transported_residuals(
    predictions: FloatArray, observations: FloatArray, radii: FloatArray,
) -> FloatArray:
    """Evaluate the log map and transport to the north-pole tangent basis.

    Callers must first check both geodesic segments against the cut locus.
    """
    cross = np.cross(predictions, observations)
    sine = np.linalg.norm(cross, axis=1)
    factor = np.divide(radii, sine, out=np.ones_like(radii), where=sine > 0.)
    tangent = np.cross(cross, predictions) * factor[:, None]

    # Rotation about a x p transports the tangent along the shortest geodesic.
    axis = np.cross(predictions, BASE)
    sin_angle = np.linalg.norm(axis, axis=1, keepdims=True)
    axis = np.divide(axis, sin_angle, out=np.zeros_like(axis), where=sin_angle > 0.)
    cosine = predictions[:, 2, None]
    rotated = (cosine * tangent + sin_angle * np.cross(axis, tangent)
               + (1. - cosine) * np.sum(tangent * axis, axis=1, keepdims=True) * axis)
    return rotated[:, :2]
