"""Fit mechanisms and kernel baselines using training trials only."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import pdist

from Ablation_Study.syn_s2_common import Row, positive_median
from real_data_baselines import huang, kcdc

from .data import N_FOLDS, FloatArray, IntArray, Listener, TrialFile
from .geometry import MeanResult, distance, frechet_means

BANDWIDTH_MULTIPLIERS = (1/8, 1/4, 1/2, 1., 2., 4.)
BANDWIDTH_TIE_TOL = 1e-12
NODES = ("X_0", "Y|X", "Y_0", "X|Y")


@dataclass(frozen=True)
class TrainingSample:
    x: FloatArray
    y: FloatArray
    files: tuple[TrialFile, ...]
    validation: tuple[IntArray, ...]
    listener_indices: IntArray | None

    @property
    def source(self) -> str:
        return "primary_development" if self.listener_indices is not None else self.files[0].path

    def reference(self, index: int) -> tuple[str, int]:
        for record in self.files:
            if index < len(record.lines):
                return record.path, int(record.lines[index])
            index -= len(record.lines)
        raise IndexError(index)


def training_sample(
    files: Sequence[TrialFile], inner_folds: dict[Listener, int] | None = None,
) -> TrainingSample:
    x = np.concatenate([record.x for record in files])
    y = np.concatenate([record.y for record in files])
    if inner_folds is None:
        return TrainingSample(x, y, tuple(files), tuple(np.array_split(np.arange(len(x)), N_FOLDS)), None)
    listener_indices = np.repeat(np.arange(len(files)), [len(record.x) for record in files])
    fold_for_listener = np.array([inner_folds[record.listener] for record in files])
    trial_folds = fold_for_listener[listener_indices]
    validation = tuple(np.flatnonzero(trial_folds == fold) for fold in range(N_FOLDS))
    return TrainingSample(x, y, tuple(files), validation, listener_indices)


def diagnostic(
    sample: TrainingSample, node: str, event: str, *,
    unit_id: str | None = None, inner_fold: int | None = None,
    multiplier: float | None = None, scale: float | None = None,
    h0: float | None = None, bandwidth: float | None = None, loss: float | None = None,
    max_gradient: float | None = None, selected: bool | None = None,
    path: str | None = None, line: int | None = None, reason: str | None = None,
) -> Row:
    return dict(
        phase=sample.files[0].phase, training_source=sample.source, node=node,
        event=event, unit_id=unit_id, inner_fold=inner_fold, multiplier=multiplier,
        scale=scale, h0=h0, bandwidth=bandwidth, loss=loss, max_gradient_norm=max_gradient,
        selected=selected, query_file=path, query_line=line, failure_reason=reason,
    )


def training_scale(points: FloatArray) -> tuple[float, float]:
    left, right = np.triu_indices(len(points), k=1)
    distances = distance(points[left], points[right])
    scale = positive_median(distances)
    return scale, positive_median(distances / scale)


def kernel_weights(
    training: FloatArray, queries: FloatArray, scale: float, bandwidth: float,
) -> FloatArray:
    standardized = distance(queries[:, None, :], training[None, :, :]) / scale
    log_weights = -.5 * (standardized / bandwidth)**2
    return np.exp(log_weights - log_weights.max(axis=1, keepdims=True))


@dataclass(frozen=True)
class KernelFit:
    inputs: FloatArray
    responses: FloatArray
    scale: float | None = None
    bandwidth: float | None = None
    failure: str | None = None

    def predict(self, queries: FloatArray) -> list[MeanResult]:
        if self.scale is None or self.bandwidth is None:
            return [MeanResult(None, None, self.failure)] * len(queries)
        weights = kernel_weights(self.inputs, queries, self.scale, self.bandwidth)
        return frechet_means(self.responses, weights)


def _max_gradient(results: Sequence[MeanResult]) -> float | None:
    return max((row.gradient_norm for row in results if row.gradient_norm is not None), default=None)


def _validation_errors(
    squared_distances: FloatArray, listener_indices: IntArray | None,
) -> FloatArray:
    if listener_indices is None:
        return squared_distances
    return np.array([squared_distances[listener_indices == listener].mean()
                     for listener in np.unique(listener_indices)])


def fit_kernel(
    sample: TrainingSample, node: str, inputs: FloatArray, responses: FloatArray,
    diagnostics: list[Row],
) -> KernelFit:
    errors: dict[float, list[float]] = {multiplier: [] for multiplier in BANDWIDTH_MULTIPLIERS}
    failed = set()
    all_indices = np.arange(len(inputs))
    for fold_number, validation in enumerate(sample.validation, 1):
        train = np.setdiff1d(all_indices, validation, assume_unique=True)
        try:
            scale, h0 = training_scale(inputs[train])
        except ValueError as error:
            diagnostics.append(diagnostic(sample, node, "cv_scale_failure",
                                          inner_fold=fold_number, reason=str(error)))
            failed.update(BANDWIDTH_MULTIPLIERS)
            continue
        for multiplier in BANDWIDTH_MULTIPLIERS:
            bandwidth = multiplier * h0
            model = KernelFit(inputs[train], responses[train], scale, bandwidth)
            predictions = model.predict(inputs[validation])
            loss = None
            if all(row.point is not None for row in predictions):
                points = np.stack([row.point for row in predictions])
                squared_distances = distance(points, responses[validation])**2
                listeners = sample.listener_indices
                fold_errors = _validation_errors(
                    squared_distances, None if listeners is None else listeners[validation],
                )
                errors[multiplier].extend(fold_errors.tolist())
                loss = float(fold_errors.mean())
            else:
                failed.add(multiplier)
                for index, result in zip(validation, predictions):
                    if result.failure is not None:
                        path, line = sample.reference(index)
                        diagnostics.append(diagnostic(
                            sample, node, "cv_query_failure", inner_fold=fold_number,
                            multiplier=multiplier, scale=scale, h0=h0, bandwidth=bandwidth,
                            max_gradient=result.gradient_norm, path=path, line=line,
                            reason=result.failure,
                        ))
            diagnostics.append(diagnostic(
                sample, node, "cv_fold", inner_fold=fold_number, multiplier=multiplier,
                scale=scale, h0=h0, bandwidth=bandwidth, loss=loss,
                max_gradient=_max_gradient(predictions),
                reason=None if loss is not None else "invalid validation prediction",
            ))

    losses = {multiplier: float(np.mean(values)) for multiplier, values in errors.items()
              if multiplier not in failed}
    best_loss = min(losses.values(), default=np.inf)
    selected = max((b for b, loss in losses.items() if loss - best_loss <= BANDWIDTH_TIE_TOL),
                   default=None)
    for multiplier in BANDWIDTH_MULTIPLIERS:
        diagnostics.append(diagnostic(
            sample, node, "cv_total", multiplier=multiplier, loss=losses.get(multiplier),
            selected=multiplier == selected,
            reason="incomplete validation" if multiplier in failed else None,
        ))
    if selected is None:
        failure = "no valid bandwidth"
        diagnostics.append(diagnostic(sample, node, "kernel_fit", reason=failure))
        return KernelFit(inputs, responses, failure=failure)
    try:
        scale, h0 = training_scale(inputs)
    except ValueError as error:
        failure = f"full training scale: {error}"
        diagnostics.append(diagnostic(sample, node, "kernel_fit", reason=failure))
        return KernelFit(inputs, responses, failure=failure)
    bandwidth = selected * h0
    diagnostics.append(diagnostic(
        sample, node, "kernel_fit", multiplier=selected, scale=scale, h0=h0,
        bandwidth=bandwidth, loss=losses[selected], selected=True,
    ))
    return KernelFit(inputs, responses, scale, bandwidth)


def fit_rej(sample: TrainingSample, diagnostics: list[Row]) -> dict[str, MeanResult | KernelFit]:
    x, y = sample.x, sample.y
    weights = np.ones((1, len(x)), dtype=np.float64)
    roots = {}
    for node, points in ((NODES[0], x), (NODES[2], y)):
        root, = frechet_means(points, weights)
        diagnostics.append(diagnostic(sample, node, "root_fit", max_gradient=root.gradient_norm,
                                      reason=root.failure))
        roots[node] = root
    return {
        **roots,
        NODES[1]: fit_kernel(sample, NODES[1], x, y, diagnostics),
        NODES[3]: fit_kernel(sample, NODES[3], y, x, diagnostics),
    }


@dataclass(frozen=True)
class KCDCModel:
    inputs: FloatArray
    child_gram: FloatArray
    factor: kcdc.Factor
    sigma: float

    def norms(self, queries: FloatArray) -> FloatArray:
        kernel_values = kcdc.gaussian_kernel(self.inputs, queries, self.sigma)
        weights = kcdc.coefficients(self.factor, kernel_values)
        return kcdc.embedding_norms(weights, self.child_gram)


def fit_kcdc(
    sample: TrainingSample, diagnostics: list[Row],
) -> tuple[KCDCModel | str, KCDCModel | str]:
    try:
        sigma = positive_median(pdist(np.concatenate((sample.x, sample.y))))
    except ValueError as error:
        diagnostics.append(diagnostic(sample, "KCDC", "kcdc_fit", reason=str(error)))
        return str(error), str(error)
    x_gram = kcdc.gaussian_kernel(sample.x, sample.x, sigma)
    y_gram = kcdc.gaussian_kernel(sample.y, sample.y, sigma)
    fits = []
    for node, inputs, parent_gram, child_gram in (
        (NODES[1], sample.x, x_gram, y_gram), (NODES[3], sample.y, y_gram, x_gram),
    ):
        try:
            factor = kcdc.parent_factor(parent_gram)
            fits.append(KCDCModel(inputs, child_gram, factor, sigma))
            failure = None
        except (ValueError, np.linalg.LinAlgError) as error:
            failure = f"KCDC factorization failed: {error}"
            fits.append(failure)
        diagnostics.append(diagnostic(sample, node, "kcdc_fit", bandwidth=sigma, reason=failure))
    return fits[0], fits[1]


class HuangPair:
    """Fit the four local models once, with one three-coordinate block per direction vector."""

    def __init__(self, sample: TrainingSample) -> None:
        self.x = huang.GaussianKernel(sample.x)
        self.y = huang.GaussianKernel(sample.y)
        x_tt = huang.center_training(self.x.tt)
        y_tt = huang.center_training(self.y.tt)
        self.x_root = huang.LikelihoodFit(x_tt, None)
        self.y_given_x = huang.LikelihoodFit(y_tt, x_tt)
        self.y_root = huang.LikelihoodFit(y_tt, None)
        self.x_given_y = huang.LikelihoodFit(x_tt, y_tt)

    def losses(self, record: TrialFile) -> tuple[float, float, float, float]:
        x_tv, x_vv = huang.center_validation(self.x.block(record.x).gram)
        y_tv, y_vv = huang.center_validation(self.y.block(record.y).gram)
        return (
            self.x_root.loss(x_tv, x_vv, None),
            self.y_given_x.loss(y_tv, y_vv, x_tv),
            self.y_root.loss(y_tv, y_vv, None),
            self.x_given_y.loss(x_tv, x_vv, y_tv),
        )


def fit_huang(sample: TrainingSample, diagnostics: list[Row]) -> HuangPair | str:
    try:
        return HuangPair(sample)
    except (ValueError, np.linalg.LinAlgError) as error:
        reason = f"{huang.CV_LIKELIHOOD} training failed: {error}"
        diagnostics.append(diagnostic(sample, "X,Y", "huang_fit_failure", reason=reason))
        return reason
