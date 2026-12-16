"""Shared generation, estimation and persistence for paired S^2 ablations."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import re
import shutil
import sys
import traceback
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from graphlib import TopologicalSorter
from hashlib import file_digest
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, Generic, Iterator, Literal, NamedTuple, TypeAlias, TypeVar

import geomstats.backend as gs
import numpy as np
from geomstats.geometry.hypersphere import Hypersphere
from numpy.random import Generator, SeedSequence, default_rng
from numpy.typing import NDArray
from geomstats.learning.frechet_mean import AdaptiveGradientDescent
from scipy.spatial import cKDTree
from scipy.special import digamma

from kernel_regression import FrechetConvergenceError, KernelFrechetRegressor

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from torch import Tensor

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]
GeometryArray: TypeAlias = "FloatArray | Tensor"
GeometryIndex: TypeAlias = "IndexArray | Tensor"
Adjacency = NDArray[np.uint8]
Parents = tuple[int, ...]
LocalSet = tuple[int, Parents]
Row = dict[str, int | float | str | None]
Tables = dict[str, list[Row]]

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METHODS = ("Full REJ", "No Jacobian", "No penalty", "Entropy Only")
STREAM_NAMES = ("graph", "mechanism", "noise", "cv")
ACTIVE_BACKEND = gs.__name__.rsplit(".", 1)[-1]
BACKEND_DEVICES = {"numpy": "cpu", "pytorch": "cuda"}
DEFAULT_CPU_WORKERS = 20


@dataclass(frozen=True)
class Config:
    simulations: int = 100
    n: int = 500
    p: int = 8
    max_indegree: int = 3
    sphere_dimension: int = 2
    dtype: str = "float64"
    first_seed: int = 20261117
    plot_seed: int = 20261118
    base: tuple[float, ...] = (0., 0., 1.)
    basis: tuple[tuple[float, ...], ...] = ((1., 0.), (0., 1.), (0., 0.))
    mechanism_scale: float = 0.2
    mechanism_bound: float = 0.4
    weight_range: tuple[float, float] = (0.6, 1.)
    bias_range: tuple[float, float] = (-0.1, 0.1)
    angle_range: tuple[float, float] = (0., 2 * np.pi)
    interaction: float = 0.3
    noise_bound: float = 0.3
    noise_rms: float = 0.1
    noise_compression: float = 0.2637629132381894
    outer_folds: int = 5
    inner_folds: int = 3
    bandwidth_multipliers: tuple[float, ...] = (0.125, 0.25, 0.5, 1., 2., 4.)
    bandwidth_tie_tol: float = 1e-12
    kernel: Literal["gaussian"] = "gaussian"
    max_iter: int = 200
    tol: float = 1e-6
    batch_size: int = 128
    entropy_k: int = 5
    score_tie_tol: float = 1e-8
    jacobian_small_angle: float = 1e-4
    cut_locus_margin: float = 1e-8
    backend: str = ACTIVE_BACKEND
    device: str = "cpu"
    plot_ylim: tuple[float, float] = (0., 1.)

    @property
    def penalty(self) -> float:
        return float(1 / np.sqrt(self.n))

    def seed(self, simulation_id: int) -> int:
        if not 1 <= simulation_id <= self.simulations:
            raise ValueError(f"Invalid simulation_id: {simulation_id}")
        return self.first_seed + simulation_id - 1


@dataclass(frozen=True)
class TrueDAG:
    """Internal node labels are zero-based and each parent tuple is sorted."""

    adjacency: Adjacency
    order: IndexArray
    parents: tuple[Parents, ...]


def random_streams(config: Config, simulation_id: int) -> tuple[SeedSequence, ...]:
    return tuple(SeedSequence(config.seed(simulation_id)).spawn(len(STREAM_NAMES)))


def verify_dag(adjacency: Adjacency, max_indegree: int) -> None:
    if np.any(np.diag(adjacency)) or np.any(adjacency.sum(axis=0) > max_indegree):
        raise ValueError("Graph has a self-loop or exceeds the in-degree limit.")
    tuple(TopologicalSorter({
        child: np.flatnonzero(column).tolist()
        for child, column in enumerate(adjacency.T)
    }).static_order())


def sample_true_dag(config: Config, simulation_id: int) -> TrueDAG:
    rng = default_rng(random_streams(config, simulation_id)[0])
    order = rng.permutation(config.p)
    adjacency = np.zeros((config.p, config.p), dtype=np.uint8)
    for position, child in enumerate(order[1:], start=1):
        count = rng.integers(0, min(config.max_indegree, position) + 1)
        if count:
            adjacency[rng.choice(order[:position], size=count, replace=False), child] = 1
    verify_dag(adjacency, config.max_indegree)
    parents = tuple(tuple(np.flatnonzero(column).tolist()) for column in adjacency.T)
    if not adjacency.any():
        raise ValueError(f"No true edges: seed {config.seed(simulation_id)}")
    return TrueDAG(adjacency, order, parents)


@dataclass(frozen=True)
class Mechanism:
    bias: tuple[float, ...]
    weights: tuple[float, ...]
    angles: tuple[float, ...]
    interactions: tuple[tuple[int, int, float], ...]


@dataclass(frozen=True)
class SimulationData:
    x: GeometryArray
    noise: FloatArray
    centers: GeometryArray
    mechanisms: dict[int, Mechanism]


@dataclass(frozen=True)
class Fold:
    train: IndexArray
    eval: IndexArray
    inner_eval: tuple[IndexArray, ...]


def runtime_info(config: Config, workers: int) -> dict[str, str]:
    """Validate the experiment mode before creating any outputs."""
    if config.backend != ACTIVE_BACKEND:
        raise ValueError(
            f"Configured backend {config.backend!r} differs from loaded {ACTIVE_BACKEND!r}; "
            "set GEOMSTATS_BACKEND before starting Python."
        )
    if BACKEND_DEVICES.get(config.backend) != config.device:
        raise ValueError(
            f"Unsupported backend/device: {config.backend}+{config.device}. "
            "Use GEOMSTATS_BACKEND=numpy with --device cpu, "
            "or GEOMSTATS_BACKEND=pytorch with --device cuda."
        )
    if config.dtype != "float64":
        raise ValueError("The experiment requires float64.")
    if workers < 1:
        raise ValueError("workers must be positive.")
    if config.device == "cpu":
        return {"actual_device": "cpu"}
    if workers != 1:
        raise ValueError("CUDA mode requires --workers 1.")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to PyTorch. Check its build and visible GPUs.")
    device = torch.cuda.current_device()
    return {
        "actual_device": f"cuda:{device}",
        "torch_version": str(torch.__version__),
        "cuda_build_version": str(torch.version.cuda),
        "gpu_model": torch.cuda.get_device_name(device),
    }


@contextmanager
def device_context(config: Config) -> Iterator[None]:
    if config.device == "cpu":
        yield
        return

    import torch

    with torch.no_grad(), torch.device(config.device):
        yield


def device_array(values: Any, config: Config) -> GeometryArray:
    if config.device == "cpu":
        return np.asarray(values, dtype=np.float64)

    import torch

    return torch.as_tensor(values, dtype=torch.float64, device=config.device).detach()


def device_indices(indices: IndexArray, config: Config) -> GeometryIndex:
    if config.device == "cpu":
        return indices

    import torch

    return torch.as_tensor(indices, dtype=torch.long, device=config.device)


def host_array(values: GeometryArray) -> FloatArray:
    if isinstance(values, np.ndarray):
        return values
    return values.detach().cpu().numpy()


def synchronize(config: Config) -> None:
    if config.device == "cuda":
        import torch

        torch.cuda.synchronize()


def sphere(config: Config) -> Hypersphere:
    with device_context(config):
        return Hypersphere(config.sphere_dimension)


def compress(v: GeometryArray) -> GeometryArray:
    squared = 1 + (v * v).sum(axis=-1, keepdims=True)
    return v / (np.sqrt(squared) if isinstance(v, np.ndarray) else squared.sqrt())


def rotation(angle: float) -> FloatArray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def draw_mechanisms(config: Config, graph: TrueDAG, rng: Generator) -> dict[int, Mechanism]:
    mechanisms = {}
    for child, parents in enumerate(graph.parents):
        if parents:
            bias = tuple(rng.uniform(*config.bias_range, size=2).tolist())
            main = [(float(rng.uniform(*config.weight_range)),
                     float(rng.uniform(*config.angle_range))) for _ in parents]
            interactions = tuple((i, j, float(rng.uniform(*config.angle_range)))
                                 for i, j in combinations(parents, 2))
            weights, angles = zip(*main)
            mechanisms[child] = Mechanism(bias, weights, angles, interactions)
    return mechanisms


def all_finite(values: GeometryArray) -> bool:
    return bool((np.isfinite(values) if isinstance(values, np.ndarray)
                 else values.isfinite()).all())


def checked_points(space: Hypersphere, points: GeometryArray, label: str) -> None:
    if not all_finite(points) or not bool(space.belongs(points).all()):
        raise ValueError(f"{label} contains nonfinite coordinates or points outside S².")


def generate_data(config: Config, simulation_id: int, graph: TrueDAG) -> SimulationData:
    _, mechanism_stream, noise_stream, _ = random_streams(config, simulation_id)
    mechanisms = draw_mechanisms(config, graph, default_rng(mechanism_stream))
    z = default_rng(noise_stream).standard_normal((config.n, config.p, 2))
    noise = config.noise_bound * compress(config.noise_compression * z)
    with device_context(config):
        x, centers = evaluate_mechanisms(config, graph, mechanisms, noise)
    return SimulationData(x, noise, centers, mechanisms)


def evaluate_mechanisms(
    config: Config, graph: TrueDAG, mechanisms: dict[int, Mechanism], noise: FloatArray,
) -> tuple[GeometryArray, GeometryArray]:
    centers = gs.empty((config.n, config.p, 3), dtype=gs.float64)
    x = gs.empty_like(centers)
    space = sphere(config)
    metric = space.metric
    basis, base = device_array(config.basis, config), device_array(config.base, config)
    bases = gs.broadcast_to(base, (config.n, 3))
    tangent_noise = device_array(noise, config) @ basis.T
    for child in graph.order.tolist():
        parents = graph.parents[child]
        direction = gs.zeros((config.n, 3), dtype=gs.float64)
        if parents:
            mechanism = mechanisms[child]
            u = {i: (x[:, i] @ basis) / config.mechanism_scale for i in parents}
            bias = device_array(mechanism.bias, config)
            v = gs.copy(gs.broadcast_to(bias, (config.n, 2)))
            for i, w, angle in zip(parents, mechanism.weights, mechanism.angles):
                phi = gs.stack((gs.sin(u[i][:, 0]), gs.tanh(u[i][:, 1])), axis=1)
                v += w * (phi @ device_array(rotation(angle).T, config))
            for i, j, angle in mechanism.interactions:
                v += config.interaction * ((u[i] * u[j]) @ device_array(rotation(angle).T, config))
            direction = config.mechanism_bound * (compress(v) @ basis.T)
        center = metric.exp(direction, bases)
        transported = metric.parallel_transport(tangent_noise[:, child], bases,
                                                direction=direction)
        centers[:, child] = center
        x[:, child] = metric.exp(transported, center)
    checked_points(space, centers, "Mechanism output")
    checked_points(space, x, "Observations")
    return x, centers


def cv_streams(config: Config, cv_seed: SeedSequence) -> tuple[SeedSequence, ...]:
    return tuple(cv_seed.spawn(1 + config.outer_folds))


def cv_splits(config: Config, simulation_id: int) -> tuple[Fold, ...]:
    outer, *inner = cv_streams(config, random_streams(config, simulation_id)[3])
    indices = np.arange(config.n)
    outer_eval = np.array_split(default_rng(outer).permutation(indices), config.outer_folds)
    folds = []
    for evaluation, seed in zip(outer_eval, inner):
        train = np.setdiff1d(indices, evaluation, assume_unique=True)
        inner_eval = tuple(np.array_split(default_rng(seed).permutation(train),
                                         config.inner_folds))
        folds.append(Fold(train, evaluation, inner_eval))
    return tuple(folds)


def residuals(space: Hypersphere, predicted: GeometryArray, observed: GeometryArray,
              config: Config) -> tuple[FloatArray, FloatArray]:
    with device_context(config):
        checked_points(space, predicted, "Predictions")
        checked_points(space, observed, "Responses")
        metric = space.metric
        theta = metric.dist(predicted, observed)
        validate_angles(theta, config)
        base = gs.broadcast_to(device_array(config.base, config), predicted.shape)
        validate_angles(metric.dist(predicted, base), config)
        tangent = metric.log(observed, predicted)
        basis = device_array(config.basis, config)
        e = metric.parallel_transport(tangent, predicted, end_point=base) @ basis
        if not all_finite(e) or not bool(gs.allclose(gs.linalg.norm(e, axis=1), theta,
                                                    rtol=1e-5, atol=1e-7)):
            raise ValueError("Residual tangent norm and geodesic distance disagree.")
    return host_array(e), host_array(theta)


def validate_angles(theta: GeometryArray, config: Config) -> None:
    if (not all_finite(theta) or bool((theta < 0.).any())
            or bool((theta >= np.pi - config.cut_locus_margin).any())):
        raise ValueError("Invalid angular distance or points too close to the cut locus.")


def log_jacobian(theta: FloatArray, config: Config) -> FloatArray:
    validate_angles(theta, config)
    result = np.empty_like(theta)
    small = theta < config.jacobian_small_angle
    squared = theta[small] ** 2
    result[small] = squared / 6 + squared**2 / 180
    large = theta[~small]
    result[~small] = np.log(large) - np.log(np.sin(large))
    return result


@dataclass(frozen=True)
class Prediction:
    prediction: GeometryArray
    max_gradient_norm: float
    scales: tuple[float, ...] = ()
    bandwidth: float | None = None
    multiplier: float | None = None
    cv_mse: tuple[float, ...] = ()


@dataclass(frozen=True)
class Components:
    entropy: float
    mean_log_jacobian: float


class ExperimentFailure(RuntimeError):
    def __init__(self, cause: Exception | str, **context: object) -> None:
        super().__init__(str(cause))
        self.context = context


class BandwidthScale(NamedTuple):
    scales: tuple[float, ...]
    h0: float


def positive_median(values: GeometryArray) -> float:
    if not all_finite(values) or bool((values < 0).any()):
        raise ValueError("Training distances must be finite and nonnegative.")
    positive = values[values > 0]
    if not len(positive):
        raise ValueError("No strictly positive pairwise training distances.")
    if isinstance(positive, np.ndarray):
        return float(np.median(positive))
    # Torch median would select the lower middle value for even counts.
    return float(positive.quantile(.5))


def training_scales(space: Hypersphere, inputs: list[GeometryArray],
                    config: Config) -> BandwidthScale:
    left, right = (device_indices(index, config)
                   for index in np.triu_indices(len(inputs[0]), k=1))
    distances = [space.metric.dist(points[left], points[right]) for points in inputs]
    scales = tuple(positive_median(d) for d in distances)
    product = gs.sqrt(sum((d / scale) ** 2 for d, scale in zip(distances, scales)))
    return BandwidthScale(scales, positive_median(product))


class RegressionSample(NamedTuple):
    inputs: list[GeometryArray]
    response: GeometryArray


def regression_sample(x: GeometryArray, child: int, parents: Parents,
                      indices: IndexArray, config: Config) -> RegressionSample:
    sample = x[device_indices(indices, config)]
    return RegressionSample([sample[:, p] for p in parents], sample[:, child])


def kernel_predict(
    space: Hypersphere, training: RegressionSample, evaluation: RegressionSample,
    scaling: BandwidthScale, multiplier: float, config: Config,
) -> tuple[GeometryArray, float]:
    bandwidth = multiplier * scaling.h0
    try:
        regressor = KernelFrechetRegressor(
            [space] * len(training.inputs), space, bandwidth, input_scales=scaling.scales,
            kernel=config.kernel, max_iter=config.max_iter, tol=config.tol,
            batch_size=config.batch_size, device=config.device)
        regressor.fit(training.inputs, training.response)
        predicted = regressor.predict(evaluation.inputs)
        return predicted, float(regressor.last_gradient_norms_.max())
    except Exception as exc:
        raise ExperimentFailure(exc, bandwidth=bandwidth, multiplier=multiplier,
                                input_scales=scaling.scales) from exc


def select_bandwidth(
    space: Hypersphere, x: GeometryArray, child: int, parents: Parents, fold: Fold,
    config: Config,
) -> tuple[float, tuple[float, ...]]:
    sums = np.zeros(len(config.bandwidth_multipliers))
    for inner_fold, evaluation in enumerate(fold.inner_eval, 1):
        try:
            train = np.setdiff1d(fold.train, evaluation, assume_unique=True)
            training = regression_sample(x, child, parents, train, config)
            validation = regression_sample(x, child, parents, evaluation, config)
            scaling = training_scales(space, training.inputs, config)
            for k, multiplier in enumerate(config.bandwidth_multipliers):
                predicted, _ = kernel_predict(space, training, validation,
                                              scaling, multiplier, config)
                dist = space.metric.dist(predicted, validation.response)
                validate_angles(dist, config)
                sums[k] += float((dist**2).sum())
        except Exception as exc:
            context = exc.context if isinstance(exc, ExperimentFailure) else {}
            raise ExperimentFailure(exc, **context, inner_fold=inner_fold) from exc
    mse = sums / len(fold.train)
    best = min(mse)
    multiplier = max(b for b, value in zip(config.bandwidth_multipliers, mse)
                     if value - best <= config.bandwidth_tie_tol)
    return multiplier, tuple(mse.tolist())


def unconditional_prediction(space: Hypersphere, ytrain: GeometryArray, eval_size: int,
                             config: Config) -> Prediction:
    checked_points(space, ytrain, "Unconditional training responses")
    mean = AdaptiveGradientDescent(
        max_iter=config.max_iter, epsilon=config.tol, init_point=ytrain[0]
    ).minimize(space, ytrain)
    checked_points(space, mean, "Unconditional Fréchet mean")
    residual = float(gs.linalg.norm(space.metric.log(ytrain, mean).mean(axis=0)))
    if not np.isfinite(residual) or residual > config.tol:
        raise FrechetConvergenceError(f"Unconditional mean gradient norm {residual:g}")
    return Prediction(gs.broadcast_to(mean, (eval_size, 3)), residual)


def fit_fold(space: Hypersphere, x: GeometryArray, child: int, parents: Parents,
             fold: Fold, config: Config) -> Prediction:
    with device_context(config):
        training = regression_sample(x, child, parents, fold.train, config)
        if not parents:
            return unconditional_prediction(space, training.response, len(fold.eval), config)
        multiplier, mse = select_bandwidth(space, x, child, parents, fold, config)
        scaling = training_scales(space, training.inputs, config)
        evaluation = regression_sample(x, child, parents, fold.eval, config)
        predicted, norm = kernel_predict(space, training, evaluation, scaling, multiplier, config)
        return Prediction(predicted, norm, scaling.scales, multiplier * scaling.h0,
                          multiplier, mse)


def knn_entropy(residual: FloatArray, k: int) -> float:
    n = len(residual)
    if residual.shape != (n, 2) or n <= k or k < 1 or not np.isfinite(residual).all():
        raise ValueError("kNN entropy requires finite 2D residuals and n > k >= 1.")
    radii = cKDTree(residual).query(residual, k=[k + 1])[0][:, 0]
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("k-th nearest-neighbor radius is nonfinite or zero.")
    return float(digamma(n) - digamma(k) + np.log(np.pi) + 2 * np.mean(np.log(radii)))


def local_score(components: Components, parent_count: int, method: str,
                config: Config) -> float:
    if parent_count < 0:
        raise ValueError("Parent count must be nonnegative.")
    return score_difference(components, parent_count, method, config)


def score_difference(change: Components, edge_count_change: int, method: str,
                     config: Config) -> float:
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    score = change.entropy
    if method in (METHODS[0], METHODS[2]):
        score -= change.mean_log_jacobian
    if method in (METHODS[0], METHODS[1]):
        score += config.penalty * edge_count_change
    return score


def classify(delta: float, tolerance: float) -> str:
    if not np.isfinite(delta):
        raise ValueError("Candidate score difference is nonfinite.")
    if delta < -tolerance:
        return "error"
    if delta > tolerance:
        return "correct"
    return "tie"


def candidate_error_rows(config: Config, simulation_id: int, n: int,
                         counts: dict[str, Counter[str]]) -> list[Row]:
    return [dict(
        simulation_id=simulation_id, seed=config.seed(simulation_id), method=method,
        candidate_count=n, error_count=counts[method]["error"],
        tie_count=counts[method]["tie"], strict_correct_count=counts[method]["correct"],
        error_rate=counts[method]["error"] / n, tie_rate=counts[method]["tie"] / n,
    ) for method in METHODS]



def summarize(errors: list[Row]) -> list[Row]:
    summary = []
    for method in METHODS:
        rows = [row for row in errors if row["method"] == method]
        rates = np.asarray([float(row["error_rate"]) for row in rows])
        q1, median, q3 = np.quantile(rates, [.25, .5, .75], method="linear")
        summary.append(dict(
            method=method, simulations=len(rates), mean_error_rate=float(rates.mean()),
            median=float(median), q1=float(q1), q3=float(q3),
            standard_deviation=float(rates.std(ddof=1)) if len(rates) > 1 else None,
            mean_tie_rate=float(np.mean([float(row["tie_rate"]) for row in rows])),
        ))
    return summary


def make_boxplot(config: Config, errors: list[Row], candidate_counts: list[int], *,
                 ylabel: str, candidate_description: str, interpretation: str = "") -> Figure:
    from matplotlib.figure import Figure

    n = len(candidate_counts)
    figure = Figure(figsize=(8, 5))
    axis = figure.add_axes((.12, .23, .84, .72))
    values = [[float(row["error_rate"]) for row in errors if row["method"] == method]
              for method in METHODS]
    if any(len(rate) != n for rate in values):
        raise ValueError("Each method must have exactly one value per plotted graph.")
    boxes = axis.boxplot(values, tick_labels=METHODS, whis=1.5, showfliers=False,
                         patch_artist=True, medianprops={"color": "black"})
    colors = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
    rng = default_rng(config.plot_seed)
    for i, (data, box, color) in enumerate(zip(values, boxes["boxes"], colors), 1):
        box.set_facecolor(color)
        box.set_alpha(.22)
        axis.scatter(i + rng.uniform(-.12, .12, n), data, s=14, alpha=.4,
                     color=color, linewidths=0, zorder=3, clip_on=False)
    axis.set_ylabel(ylabel)
    axis.set_ylim(config.plot_ylim)
    axis.set_yticks(np.linspace(*config.plot_ylim, 6))
    axis.grid(axis="y", alpha=.22)
    prefix = "Diagnostic (partial run). " if n != config.simulations else ""
    figure.text(.12, .045, (
        f"{prefix}p={config.p}, n={config.n}, maximum in-degree ≤{config.max_indegree}. "
        f"{n} random DAGs from predetermined seeds.\n"
        f"Each method: {n} simulation values, using {candidate_description} "
        f"({min(candidate_counts)}–{max(candidate_counts)} per DAG).\n"
        f"Compressed Gaussian noise, RMS={config.noise_rms} rad.{interpretation}"
    ), fontsize=8)
    return figure


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def fit_local_set(
    config: Config, simulation_id: int, local_set: LocalSet, x: GeometryArray,
    folds: tuple[Fold, ...],
) -> tuple[list[Row], Row, Components]:
    space = sphere(config)
    node, parents = local_set
    context = dict(simulation_id=simulation_id, seed=config.seed(simulation_id),
                   node=node+1, parents=[p+1 for p in parents])
    local_keys = dict(simulation_id=simulation_id, node=node+1,
                      parents=json_text(context["parents"]))
    fold_components, fold_rows = [], []
    for fold_id, fold in enumerate(folds, 1):
        fit = None
        try:
            fit = fit_fold(space, x, node, parents, fold, config)
            observed = x[device_indices(fold.eval, config), node]
            e, theta = residuals(space, fit.prediction, observed, config)
            h = knn_entropy(e, config.entropy_k)
            j = float(log_jacobian(theta, config).mean())
            if not np.isfinite([h, j]).all():
                raise ValueError("Nonfinite fold entropy or log Jacobian.")
        except Exception as exc:
            details = dict(bandwidth=None, multiplier=None)
            if fit is not None:
                details.update(bandwidth=fit.bandwidth, multiplier=fit.multiplier)
            if isinstance(exc, ExperimentFailure):
                details.update(exc.context)
            raise ExperimentFailure(str(exc), **context, fold=fold_id, **details) from exc
        fold_rows.append(dict(
            **local_keys, fold=fold_id, n_train=len(fold.train), n_eval=len(fold.eval),
            bandwidth_multiplier=fit.multiplier, bandwidth=fit.bandwidth,
            input_scales=json_text(fit.scales), cv_mse=json_text(fit.cv_mse),
            entropy=h, mean_log_jacobian=j, max_gradient_norm=fit.max_gradient_norm))
        fold_components.append((len(fold.eval) * h, len(fold.eval) * j))
    h, j = np.sum(fold_components, axis=0) / config.n
    local = Components(float(h), float(j))
    return fold_rows, dict(**local_keys, **asdict(local)), local


def fit_local_sets(
    config: Config, simulation_id: int, local_sets: tuple[LocalSet, ...], x: GeometryArray,
    folds: tuple[Fold, ...],
    log: logging.Logger, pool: ProcessPoolExecutor | None,
) -> tuple[list[Row], list[Row], dict[LocalSet, Components]]:
    fits = {}
    if pool is None:
        for i, key in enumerate(local_sets, 1):
            fits[key] = fit_local_set(config, simulation_id, key, x, folds)
            report_fit_progress(log, simulation_id, i, len(local_sets))
    else:
        pending: dict[Future[tuple[list[Row], Row, Components]], LocalSet] = {
            pool.submit(fit_local_set, config, simulation_id, key, x, folds): key for key in local_sets
        }
        try:
            for i, future in enumerate(as_completed(pending), 1):
                fits[pending[future]] = future.result()
                report_fit_progress(log, simulation_id, i, len(local_sets))
        finally:
            for future in pending:
                future.cancel()
    return (
        [row for key in local_sets for row in fits[key][0]],
        [fits[key][1] for key in local_sets],
        {key: fits[key][2] for key in local_sets},
    )


def report_fit_progress(log: logging.Logger, simulation_id: int, done: int, total: int) -> None:
    if done % 5 == 0 or done == total:
        log.info("Simulation %03d: %d/%d local parent sets fitted", simulation_id, done, total)


TABLE_KEYS = {
    "graphs": ("simulation_id",),
    "local_fold_scores": ("simulation_id", "node", "parents", "fold"),
    "local_scores": ("simulation_id", "node", "parents"),
    "candidate_scores": ("simulation_id", "candidate_id", "method"),
    "simulation_errors": ("simulation_id", "method"),
}


def validate_table_keys(tables: Tables, config: Config, simulation_id: int,
                        local_sets: tuple[LocalSet, ...], candidate_count: int) -> None:
    local = {(simulation_id, j+1, json_text([p+1 for p in ps]))
             for j, ps in local_sets}
    candidate_ids = range(1, candidate_count + 1)
    expected_keys = {
        "graphs": {(simulation_id,)},
        "local_fold_scores": {key + (f,) for key in local
                              for f in range(1, config.outer_folds+1)},
        "local_scores": local,
        "candidate_scores": {(simulation_id, i, method)
                             for i in candidate_ids for method in METHODS},
        "simulation_errors": {(simulation_id, method) for method in METHODS},
    }
    for table, columns in TABLE_KEYS.items():
        keys = [tuple(row[c] for c in columns) for row in tables[table]]
        if len(keys) != len(expected_keys[table]) or set(keys) != expected_keys[table]:
            raise ValueError(f"Invalid row count or keys in {table} for simulation {simulation_id}.")


GraphType = TypeVar("GraphType", bound=TrueDAG)


@dataclass(frozen=True)
class SimulationDesign(Generic[GraphType]):
    graph: GraphType
    local_sets: tuple[LocalSet, ...]
    metadata: Row

    @property
    def candidate_count(self) -> int:
        return int(self.metadata["candidate_count"])


CandidateScorer = Callable[
    [Config, int, GraphType, dict[LocalSet, Components]], tuple[list[Row], list[Row]]
]
TableValidator = Callable[[Tables, Config, int, SimulationDesign[GraphType]], None]


def seed_record(seed: SeedSequence) -> dict[str, object]:
    return dict(entropy=seed.entropy, spawn_key=list(seed.spawn_key))


def seed_manifest(config: Config) -> dict[str, object]:
    manifest = {}
    for simulation_id in range(1, config.simulations+1):
        streams = random_streams(config, simulation_id)
        manifest[str(simulation_id)] = dict(
            seed=config.seed(simulation_id),
            **{name: seed_record(ss) for name, ss in zip(STREAM_NAMES, streams)},
            cv_substreams={
                name: seed_record(ss) for name, ss in zip(
                    ["outer", *(f"inner_{i}" for i in range(1, config.outer_folds+1))],
                    cv_streams(config, streams[3]),
                )
            },
        )
    return manifest


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def run_configuration(config: Config, runtime: dict[str, str],
                      entry_path: Path) -> dict[str, object]:
    return dict(
        **asdict(config), **runtime, penalty=config.penalty, rng="SeedSequence / PCG64",
        noise_family="0.3 C(a Z), Z ~ N_2(0, I_2)", log_base="e",
        graph_distribution="Random topological order; uniform feasible in-degree",
        methods=dict(zip(METHODS, ["H - J + lambda * |P|", "H + lambda * |P|",
                                  "H - J", "H"])),
        classifications=dict(error="delta < -tau", tie="abs(delta) <= tau",
                             correct="delta > tau"),
        entropy="2D Kozachenko–Leonenko kNN, radius convention",
        sha256={path.name: digest(path) for path in (
            entry_path, Path(__file__), PROJECT_ROOT / "kernel_regression.py",
        )},
        versions=dict(python=platform.python_version(), **{
            name: version(name) for name in ("geomstats", "numpy", "scipy", "matplotlib")
        }),
        platform=platform.platform(),
    )


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
                         + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[Row]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def data_paths(run_dir: Path, simulation_id: int) -> tuple[Path, Path]:
    stem = run_dir / "simulations" / f"sim_{simulation_id:03}"
    return stem.with_suffix(".npz"), stem.with_name(f"{stem.name}_mechanisms.json")


def save_dataset(run_dir: Path, simulation_id: int, graph: TrueDAG, data: SimulationData,
                 folds: tuple[Fold, ...]) -> None:
    path, mechanism_path = data_paths(run_dir, simulation_id)
    arrays = dict(X=host_array(data.x), e=data.noise, mechanism_outputs=host_array(data.centers),
                  adjacency=graph.adjacency, topological_order=graph.order+1)
    # CV arrays have unequal lengths. Separate keys keep the NPZ pickle-free.
    for f, fold in enumerate(folds, 1):
        arrays[f"outer_{f}_train"] = fold.train
        arrays[f"outer_{f}_eval"] = fold.eval
        for inner, evaluation in enumerate(fold.inner_eval, 1):
            arrays[f"outer_{f}_inner_{inner}_eval"] = evaluation
            arrays[f"outer_{f}_inner_{inner}_train"] = np.setdiff1d(
                fold.train, evaluation, assume_unique=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)

    mechanisms = {}
    for child, m in data.mechanisms.items():
        mechanisms[str(child+1)] = dict(
            bias=m.bias,
            main_effects=[dict(parent=p+1, w=w, angle=a)
                          for p, w, a in zip(graph.parents[child], m.weights, m.angles)],
            interactions=[dict(parents=[i+1, j+1], angle=a) for i, j, a in m.interactions],
        )
    write_json(mechanism_path, mechanisms)


def checkpoint_path(run_dir: Path, simulation_id: int) -> Path:
    return run_dir / "checkpoints" / f"sim_{simulation_id:03}.json"


def simulate(
    config: Config, simulation_id: int, design: SimulationDesign[GraphType],
    run_dir: Path, config_id: str, log: logging.Logger, pool: ProcessPoolExecutor | None,
    score: CandidateScorer[GraphType], validate: TableValidator[GraphType],
) -> Tables:
    synchronize(config)
    start = perf_counter()
    phase = "generation and saving input data"
    try:
        data = generate_data(config, simulation_id, design.graph)
        folds = cv_splits(config, simulation_id)
        save_dataset(run_dir, simulation_id, design.graph, data, folds)
        synchronize(config)
        generated = perf_counter()
        log.info("Simulation %03d seed=%d: inputs saved in %.2fs; %d candidates",
                 simulation_id, config.seed(simulation_id), generated-start, design.candidate_count)
        phase = "cross-fitting and fold scoring"
        fold_rows, local_rows, components = fit_local_sets(
            config, simulation_id, design.local_sets, data.x, folds, log, pool)
        synchronize(config)
        fitted = perf_counter()
        phase = "candidate comparisons and checkpoint"
        candidate_rows, errors = score(config, simulation_id, design.graph, components)
        tables = dict(graphs=[design.metadata],
                      local_fold_scores=fold_rows, local_scores=local_rows,
                      candidate_scores=candidate_rows, simulation_errors=errors)
        validate(tables, config, simulation_id, design)
        paths = data_paths(run_dir, simulation_id)
        write_json(checkpoint_path(run_dir, simulation_id), dict(
            simulation_id=simulation_id, seed=config.seed(simulation_id),
            config_sha256=config_id, data_sha256={p.name: digest(p) for p in paths},
            tables=tables))
        finished = perf_counter()
        log.info("Simulation %03d saved: generation %.2fs; fit and fold scores %.2fs; "
                 "candidate comparison and save %.2fs; total %.2fs", simulation_id,
                 generated-start, fitted-generated, finished-fitted, finished-start)
        return tables
    except Exception as exc:
        context = dict(simulation_id=simulation_id, seed=config.seed(simulation_id),
                       node=None, parents=None, fold=None, inner_fold=None, bandwidth=None)
        if isinstance(exc, ExperimentFailure):
            context.update(exc.context)
        raise ExperimentFailure(exc, **context, phase=phase) from exc


def load_checkpoint(run_dir: Path, config: Config, simulation_id: int,
                    design: SimulationDesign[GraphType], config_id: str,
                    validate: TableValidator[GraphType]) -> Tables:
    checkpoint = read_json(checkpoint_path(run_dir, simulation_id))
    if (checkpoint["config_sha256"] != config_id
            or checkpoint["simulation_id"] != simulation_id
            or checkpoint["seed"] != config.seed(simulation_id)):
        raise ValueError(f"Checkpoint identity mismatch in simulation {simulation_id}.")
    paths = data_paths(run_dir, simulation_id)
    if checkpoint["data_sha256"] != {p.name: digest(p) for p in paths}:
        raise ValueError(f"Input data checksum mismatch in simulation {simulation_id}.")
    tables = checkpoint["tables"]
    validate(tables, config, simulation_id, design)
    return tables


def export_results(config: Config, output_dir: Path,
                   complete: dict[int, Tables], diagnostic_plot: bool,
                   plot: Callable[[Config, list[Row], list[int]], Figure],
                   figure_stem: str, *, details: bool) -> None:
    if not complete:
        return
    results = {
        name: [row for simulation_id in sorted(complete) for row in complete[simulation_id][name]]
        for name in TABLE_KEYS
    }
    errors = results["simulation_errors"]
    summary = summarize(errors)
    if details:
        for name, rows in results.items():
            write_csv(output_dir / f"{name}.csv", rows)
    official = set(complete) == set(range(1, config.simulations + 1))
    if official or diagnostic_plot or not details:
        prefix = "diagnostic_" if details and not official else ""
        counts = [int(row["candidate_count"]) for row in results["graphs"]]
        write_csv(output_dir / f"{prefix}summary.csv", summary)
        figure = plot(config, errors, counts)
        figure.savefig(output_dir / f"{prefix}{figure_stem}.pdf", metadata={"CreationDate": None})


@contextmanager
def lock_run(run_dir: Path) -> Iterator[None]:
    # Keep the lock outside the published directory so it survives replacement.
    with run_dir.with_name(f".{run_dir.name}.lock").open("a+b") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock run directory {run_dir}; it may be in use.") from exc
        yield


def publish_run(staged: Path, run_dir: Path, previous: Path) -> None:
    if run_dir.exists():
        run_dir.replace(previous)
    try:
        staged.replace(run_dir)
    except BaseException:
        if previous.exists() and not run_dir.exists():
            previous.replace(run_dir)
        raise
    if previous.exists():
        shutil.rmtree(previous)


@contextmanager
def staged_run(run_dir: Path, *, resume: bool, details: bool) -> Iterator[tuple[Path, Path]]:
    """Yield the checkpoint workspace and the directory to publish on completion."""
    if run_dir.name in ("", ".."):
        raise ValueError("A named output directory is required.")
    run_dir = run_dir.parent.resolve() / run_dir.name
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with lock_run(run_dir):
        previous = run_dir.with_name(f".{run_dir.name}.previous")
        for path in (run_dir, previous):
            if path.resolve() != path or (path.exists() and not path.is_dir()):
                raise ValueError(f"Expected a regular run directory at {path}.")
        # A process interrupted between the two renames can leave a backup.
        if previous.exists():
            if run_dir.exists():
                shutil.rmtree(previous)
            else:
                previous.replace(run_dir)
        if resume and not ((run_dir / "config.json").is_file() and (run_dir / "checkpoints").is_dir()):
            raise ValueError("--resume requires a compatible detailed run with checkpoints.")
        with TemporaryDirectory(prefix=f".{run_dir.name}-", dir=run_dir.parent) as temporary:
            workspace = Path(temporary)
            work_dir = workspace / "work" / run_dir.name
            work_dir.parent.mkdir()
            if resume:
                work_dir.mkdir()
                for name in ("config.json", "seeds.json", "failure.json", "run.log"):
                    path = run_dir / name
                    if path.is_file():
                        shutil.copy2(path, work_dir / name)
                for name in ("simulations", "checkpoints"):
                    path = run_dir / name
                    if path.is_dir():
                        shutil.copytree(path, work_dir / name)
            output_dir = work_dir if details else workspace / "compact"
            if not details:
                output_dir.mkdir()
            try:
                yield work_dir, output_dir
            except (Exception, KeyboardInterrupt) as exc:
                interrupted = isinstance(exc, KeyboardInterrupt)
                failed_simulation = (isinstance(exc, ExperimentFailure)
                                     and exc.context.get("phase") != "resume")
                recoverable = resume and (interrupted or failed_simulation)
                if (details and (work_dir / "failure.json").is_file()
                        and (recoverable or not run_dir.exists())):
                    publish_run(work_dir, run_dir, previous)
                raise
            else:
                publish_run(output_dir, run_dir, previous)


def prepare_run(config: Config, run_dir: Path, resume: bool, settings: dict[str, object]) -> str:
    seeds = seed_manifest(config)
    config_path = run_dir / "config.json"
    seeds_path = run_dir / "seeds.json"
    if resume:
        if (json_text(read_json(config_path)) != json_text(settings)
                or read_json(seeds_path) != seeds):
            raise ValueError("Configuration, code, environment or seeds changed; use a new run ID.")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "simulations").mkdir()
        (run_dir / "checkpoints").mkdir()
        write_json(config_path, settings)
        write_json(seeds_path, seeds)
    return digest(config_path)


def run_batch(
    config: Config, run_dir: Path, *,
    experiment: str, entry_path: Path, identity: dict[str, str],
    build_design: Callable[[Config, int], SimulationDesign[GraphType]],
    score: CandidateScorer[GraphType], validate: TableValidator[GraphType],
    plot: Callable[[Config, list[Row], list[int]], Figure], figure_stem: str,
    start: int = 1, stop: int | None = None,
    resume: bool = False, diagnostic_plot: bool = False, workers: int = 1, details: bool = False,
) -> int:
    stop = stop if stop is not None else config.simulations
    if not 1 <= start <= stop <= config.simulations:
        raise ValueError("Simulation range must be within the planned IDs.")
    runtime = runtime_info(config, workers)
    settings = run_configuration(config, runtime, entry_path)
    with staged_run(run_dir, resume=resume, details=details) as (work_dir, output_dir):
        config_id = prepare_run(config, work_dir, resume, {**settings, **identity})
        log = logging.Logger(experiment, level=logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        handlers = (logging.FileHandler(work_dir / "run.log", encoding="utf-8"),
                    logging.StreamHandler())
        for handler in handlers:
            handler.setFormatter(fmt)
            log.addHandler(handler)
        complete: dict[int, Tables] = {}
        failure_path = work_dir / "failure.json"
        pool = None
        try:
            log.info("Run %s: simulations %03d-%03d, workers=%d, backend=%s, dtype=%s, %s",
                     work_dir.name, start, stop, workers, config.backend, config.dtype,
                     ", ".join(f"{key}={value}" for key, value in runtime.items()))
            previous_failure = read_json(failure_path) if failure_path.exists() else None
            failed_id = previous_failure.get("context", {}).get("simulation_id") if previous_failure else None
            if failed_id is not None and not start <= failed_id <= stop:
                raise ValueError(f"Resume range must include unresolved simulation {failed_id}.")
            graph_start = perf_counter()
            designs = {i: build_design(config, i) for i in range(1, config.simulations+1)}
            log.info("Preflight verified %d graphs and %d candidates in %.2fs",
                     len(designs), sum(design.candidate_count for design in designs.values()),
                     perf_counter()-graph_start)
            for i, design in designs.items():
                if checkpoint_path(work_dir, i).exists():
                    complete[i] = load_checkpoint(work_dir, config, i, design, config_id, validate)
            log.info("%d previously completed simulations verified", len(complete))
            if workers > 1:
                pool = ProcessPoolExecutor(max_workers=workers)
            for i in range(start, stop+1):
                if i not in complete:
                    complete[i] = simulate(config, i, designs[i], work_dir, config_id,
                                           log, pool, score, validate)
                if i == failed_id:
                    failure_path.unlink()
            export_results(config, output_dir, complete, diagnostic_plot, plot, figure_stem, details=details)
            failure_path.unlink(missing_ok=True)
            log.info("Exported %d/%d complete simulations", len(complete), config.simulations)
            return len(complete)
        except (Exception, KeyboardInterrupt) as exc:
            log.exception("Run stopped (%d completed simulations)", len(complete))
            context = exc.context if isinstance(exc, ExperimentFailure) else {}
            failure = dict(exception=type(exc).__name__, message=str(exc),
                           context=context, traceback=traceback.format_exc(),
                           complete_simulations=sorted(complete))
            # Preserve an earlier unresolved failure when a resume command is invalid.
            if context or not failure_path.exists():
                write_json(failure_path, failure)
            if details and isinstance(exc, ExperimentFailure):
                export_results(config, output_dir, complete, diagnostic_plot, plot, figure_stem, details=details)
            raise
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
            for handler in handlers:
                handler.close()
                log.removeHandler(handler)


def parse_run_args(description: str | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run-id", required=True, help="Output directory name")
    parser.add_argument("--start", type=int, default=1, help="First simulation ID")
    parser.add_argument("--stop", type=int, default=Config().simulations, help="Last simulation ID")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Use numpy+cpu or pytorch+cuda (set GEOMSTATS_BACKEND before launch)")
    parser.add_argument("--workers", type=int, help=f"Local workers (default: {DEFAULT_CPU_WORKERS} on CPU, 1 on CUDA)")
    parser.add_argument("--resume", action="store_true", help="Verify and continue a compatible detailed run")
    parser.add_argument("--details", action="store_true",
                        help="Also publish the complete tables, diagnostics, PDF and checkpoints")
    parser.add_argument("--diagnostic-plot", action="store_true", help="Include labeled partial plots in detailed output")
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 1 if args.device == "cuda" else DEFAULT_CPU_WORKERS
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id) is None:
        parser.error("--run-id must start with a letter or digit and use only letters, digits, _ or -")
    return args
