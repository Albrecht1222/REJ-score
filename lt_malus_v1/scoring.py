"""Cross-fitted local scores for the Light Tunnel parent-set comparisons."""

from __future__ import annotations

import json
from typing import NamedTuple

import numpy as np
from scipy.linalg import LinAlgError
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.special import digamma

from Ablation_Study.syn_s2_common import Row, positive_median
from real_data_baselines import huang, kcdc
from real_data_baselines.huang import CV_LIKELIHOOD, CVLikelihoodBlock, GramBlocks

from .data import ANGLE_NODES, COMMANDS, INNER_FOLDS, LOCAL_KEYS, OUTER_FOLDS
from .data import FloatArray, Fold, IndexArray, LocalKey, Parents, blocked_folds

REJ = "rej_entropy"
KCDC_PARENT = "KCDC (parent-set adaptation)"
BANDWIDTH_MULTIPLIERS = (1 / 8, 1 / 4, 1 / 2, 1., 2., 4.)
BANDWIDTH_TOL = 1e-12
CUT_TOL = 1e-8
ENTROPY_K = 10


class RejTraining(NamedTuple):
    scales: tuple[float, ...]
    h0: float
    eval_distance_squared: FloatArray


def wrap(angle: FloatArray) -> FloatArray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rej_training(inputs: tuple[FloatArray, ...], fold: Fold) -> RejTraining:
    first, second = np.triu_indices(len(fold.train), k=1)
    distances = [np.abs(wrap(x[fold.train[first]] - x[fold.train[second]])) for x in inputs]
    scales = tuple(positive_median(distance) for distance in distances)
    train_squared = sum((distance / scale) ** 2 for distance, scale in zip(distances, scales))
    h0 = positive_median(np.sqrt(train_squared))
    eval_squared = sum(
        (wrap(x[fold.held_out, None] - x[fold.train]) / scale) ** 2
        for x, scale in zip(inputs, scales)
    )
    return RejTraining(scales, h0, eval_squared)


def predict(
    train: FloatArray, eval_size: int, circular: bool,
    eval_distance_squared: FloatArray | None = None, bandwidth: float | None = None,
) -> FloatArray:
    if circular and np.ptp(train) >= np.pi:
        raise ValueError("angular training support spans at least pi")
    # In the given open semicircle the arithmetic mean is the intrinsic Fréchet mean.
    if eval_distance_squared is None:
        prediction = np.full(eval_size, float(train.mean()))
    else:
        assert bandwidth is not None
        log_weights = -eval_distance_squared / (2 * bandwidth**2)
        log_weights -= log_weights.max(axis=1, keepdims=True)
        weights = np.exp(log_weights)
        prediction = (weights @ train) / weights.sum(axis=1)
    if not np.isfinite(prediction).all():
        raise ValueError("REJ prediction is nonfinite")
    return wrap(prediction) if circular else prediction


def residuals(observed: FloatArray, predicted: FloatArray, circular: bool) -> FloatArray:
    error = observed - predicted
    if circular:
        error = wrap(error)
        if np.any(np.pi - np.abs(error) <= CUT_TOL):
            raise ValueError("angular residual meets cut-locus tolerance")
    if not np.isfinite(error).all():
        raise ValueError("REJ residual is nonfinite")
    return error


def select_bandwidth(
    inputs: tuple[FloatArray, ...], response: FloatArray, train: IndexArray, circular: bool,
) -> tuple[float | None, dict[float, float | None], dict[float, str]]:
    totals = dict.fromkeys(BANDWIDTH_MULTIPLIERS, 0.0)
    failures = {}
    for fold in blocked_folds(train, INNER_FOLDS):
        try:
            training = rej_training(inputs, fold)
        except ValueError as exc:
            for multiplier in BANDWIDTH_MULTIPLIERS:
                failures.setdefault(multiplier, str(exc))
            break
        for multiplier in BANDWIDTH_MULTIPLIERS:
            if multiplier in failures:
                continue
            try:
                fitted = predict(response[fold.train], len(fold.held_out), circular,
                                 training.eval_distance_squared, training.h0 * multiplier)
                error = residuals(response[fold.held_out], fitted, circular)
                loss = float(error @ error)
                if not np.isfinite(loss):
                    raise ValueError("inner squared prediction loss is nonfinite")
                totals[multiplier] += loss
            except ValueError as exc:
                failures[multiplier] = str(exc)
    losses = {multiplier: None if multiplier in failures else total / len(train)
              for multiplier, total in totals.items()}
    valid = {multiplier: loss for multiplier, loss in losses.items() if loss is not None}
    if not valid:
        return None, losses, failures
    best_loss = min(valid.values())
    chosen = max(multiplier for multiplier, loss in valid.items()
                 if loss - best_loss <= BANDWIDTH_TOL)
    return chosen, losses, failures


def entropy_radii(error: FloatArray, k: int = ENTROPY_K) -> FloatArray:
    if not 0 < k < len(error) or not np.isfinite(error).all():
        raise ValueError("1D entropy requires finite residuals and n > k >= 1")
    points = error[:, None]
    return cKDTree(points).query(points, k=[k + 1])[0][:, 0]


def entropy_from_radii(radii: FloatArray, k: int = ENTROPY_K) -> float:
    if np.any(radii <= 0) or not np.isfinite(radii).all():
        raise ValueError(f"k={k} nearest-neighbor radius is zero or nonfinite")
    return float(digamma(len(radii)) - digamma(k) + np.log(2) + np.log(radii).mean())


def _score_rej(
    row: Row, parents: Parents, inputs: tuple[FloatArray, ...], response: FloatArray,
    fold: Fold, circular: bool,
) -> None:
    try:
        if inputs:
            chosen, losses, failures = select_bandwidth(inputs, response, fold.train, circular)
            row.update(bandwidth_multiplier=chosen, inner_losses=json.dumps(losses),
                       inner_failures=json.dumps(failures))
            if chosen is None:
                raise ValueError("no eligible inner-CV bandwidth")
            training = rej_training(inputs, fold)
            bandwidth = training.h0 * chosen
            row.update(parent_scales=json.dumps(dict(zip(parents, training.scales))),
                       h0=training.h0, bandwidth=bandwidth)
            fitted = predict(response[fold.train], len(fold.held_out), circular,
                             training.eval_distance_squared, bandwidth)
        else:
            fitted = predict(response[fold.train], len(fold.held_out), circular)
        error = residuals(response[fold.held_out], fitted, circular)
        mean = float(error.mean())
        centered = error - mean
        variance_sum = float(centered @ centered)
        lag_one = (float(centered[1:] @ centered[:-1]) / variance_sum
                   if len(error) > 1 and np.ptp(error) > 0 else None)
        row.update(prediction_loss=float(np.mean(error**2)), residual_mean=mean,
                   residual_std=float(np.std(error)), residual_acf1=lag_one, mean_log_jacobian=0.)
        radii = entropy_radii(error)
        zero_count = int(np.count_nonzero(radii == 0))
        minimum = float(radii.min())
        row.update(zero_radius_count=zero_count, zero_radius_rate=zero_count / len(error),
                   min_radius=minimum if np.isfinite(minimum) else None)
        row["score"] = entropy_from_radii(radii)
    except ValueError as exc:
        row.update(status="unscorable", reason=str(exc))


def node_features(values: FloatArray, circular: bool) -> FloatArray:
    return np.column_stack((np.cos(values), np.sin(values))) if circular else values[:, None]


def cv_likelihood_block(values: FloatArray, fold: Fold, circular: bool) -> CVLikelihoodBlock:
    features = node_features(values, circular)
    return huang.GaussianKernel(features[fold.train]).block(features[fold.held_out])


class CVLikelihoodFold:
    """Cache the raw block kernels and centered response/parent matrices within one outer fold."""

    def __init__(self, nodes: dict[str, FloatArray], fold: Fold) -> None:
        self.blocks: dict[str, CVLikelihoodBlock] = {}
        self.failures: dict[str, str] = {}
        for node, values in nodes.items():
            try:
                self.blocks[node] = cv_likelihood_block(values, fold, node in ANGLE_NODES)
            except ValueError as exc:
                self.failures[node] = str(exc)
        self.responses: dict[str, GramBlocks] = {}
        self.parents: dict[Parents, GramBlocks | None] = {}

    def score(self, row: Row, child: str, parents: Parents) -> None:
        try:
            involved = (child, *parents)
            failed = [f"{node}: {self.failures[node]}" for node in involved if node in self.failures]
            if failed:
                raise ValueError("; ".join(failed))
            widths = {node: self.blocks[node].width for node in involved}
            row.update(kernel_widths=json.dumps(widths),
                       degenerate_blocks=json.dumps([node for node in involved
                                                     if widths[node] is None]))
            if child not in self.responses:
                self.responses[child] = huang.center_gram(self.blocks[child].gram)
            if parents not in self.parents:
                self.parents[parents] = huang.parent_gram(tuple(self.blocks[node] for node in parents))
            row["score"] = huang.cv_likelihood_loss(self.responses[child], self.parents[parents])
        except (LinAlgError, ValueError) as exc:
            row.update(status="unscorable", reason=str(exc))


class KCDCParentFold:
    """Single-direction norm variance for nested parent sets in one light condition."""

    def __init__(self, nodes: dict[str, FloatArray], fold: Fold) -> None:
        self.widths: dict[str, float] = {}
        self.train_grams: dict[str, FloatArray] = {}
        self.cross_grams: dict[str, FloatArray] = {}
        self.failures: dict[str, str] = {}
        self.weights: dict[Parents, FloatArray] = {}
        for node, values in nodes.items():
            features = node_features(values, node in ANGLE_NODES)
            train = features[fold.train]
            try:
                width = positive_median(pdist(train))
            except ValueError as exc:
                self.failures[node] = str(exc)
                continue
            self.widths[node] = width
            self.train_grams[node] = kcdc.gaussian_kernel(train, train, width)
            if node in COMMANDS:
                self.cross_grams[node] = kcdc.gaussian_kernel(train, features[fold.held_out], width)

    def _weights(self, parents: Parents) -> FloatArray:
        # Cache the solved system across children that share this parent set.
        if parents not in self.weights:
            train = self.train_grams[parents[0]]
            cross = self.cross_grams[parents[0]]
            for node in parents[1:]:
                train = train * self.train_grams[node]
                cross = cross * self.cross_grams[node]
            self.weights[parents] = kcdc.coefficients(kcdc.parent_factor(train), cross)
        return self.weights[parents]

    def score(self, row: Row, child: str, parents: Parents) -> None:
        row["analytic_empty"] = not parents
        if not parents:
            # Every query has the same unconditional embedding, even for a constant response.
            row.update(score=0., kernel_widths="{}")
            return
        involved = (child, *parents)
        row["kernel_widths"] = json.dumps({node: self.widths.get(node) for node in involved})
        try:
            for node in involved:
                if node in self.failures:
                    raise ValueError(f"{node}: {self.failures[node]}")
            norms = kcdc.embedding_norms(self._weights(parents), self.train_grams[child])
            if not np.isfinite(norms).all():
                raise ValueError("Invalid KCDC embedding norm")
            score = float(np.var(norms, ddof=0))
            if not np.isfinite(score):
                raise ValueError("Nonfinite KCDC variance")
            row["score"] = score
        except (LinAlgError, ValueError) as exc:
            row.update(status="unscorable", reason=str(exc))


def _ranges(indices: IndexArray, offset: int = 0) -> str:
    """Serialize inclusive index ranges, preserving the gap in outer training rows."""
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    return json.dumps([[int(part[0]) + offset, int(part[-1]) + offset]
                       for part in np.split(indices, breaks)])


def fold_scores(condition: str, nodes: dict[str, FloatArray]) -> list[Row]:
    rows: dict[LocalKey, list[Row]] = {key: [] for key in LOCAL_KEYS}
    for index, fold in enumerate(blocked_folds(np.arange(len(nodes["A1"])), OUTER_FOLDS)):
        cv_fold = CVLikelihoodFold(nodes, fold)
        kcdc_fold = KCDCParentFold(nodes, fold)
        fold_info = dict(
            outer_fold=index, n_train=len(fold.train), n_held_out=len(fold.held_out),
            train_indices=_ranges(fold.train), held_out_indices=_ranges(fold.held_out),
            train_source_lines=_ranges(fold.train, offset=2),
            held_out_source_lines=_ranges(fold.held_out, offset=2),
        )
        for child, parents in LOCAL_KEYS:
            base: Row = dict(
                condition=condition, child=child, parents=json.dumps(parents), **fold_info,
                status="ok", reason=None, score=None, bandwidth_multiplier=None, bandwidth=None,
                h0=None, parent_scales=None, inner_losses=None, inner_failures=None,
                prediction_loss=None, residual_mean=None, residual_std=None, residual_acf1=None,
                mean_log_jacobian=None, zero_radius_count=None, zero_radius_rate=None,
                min_radius=None, kernel_widths=None, degenerate_blocks=None, analytic_empty=None,
            )
            rej_row = dict(base, estimator=REJ)
            _score_rej(rej_row, parents, tuple(nodes[node] for node in parents),
                       nodes[child], fold, child in ANGLE_NODES)
            kcdc_row = dict(base, estimator=KCDC_PARENT)
            kcdc_fold.score(kcdc_row, child, parents)
            cv_row = dict(base, estimator=CV_LIKELIHOOD)
            cv_fold.score(cv_row, child, parents)
            rows[child, parents].extend((rej_row, kcdc_row, cv_row))
    return [row for local_rows in rows.values() for row in local_rows]
