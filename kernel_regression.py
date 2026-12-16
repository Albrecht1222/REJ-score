"""Kernel-weighted Frechet regression with Geomstats geometry.

Implements the squared-distance case Gamma(t)=t**2 of Hein (2009),
"Robust Nonparametric Regression with Metric-Space Valued Output", Def. 2:
https://papers.nips.cc/paper_files/paper/2009/file/92977ae4d2ba21425a59afb269c2a14e-Paper.pdf

    D(x, z)**2 = sum_r (d_r(x_r, z_r) / s_r)**2
    w_i(x) = k(D(x, X_i) / h) / sum_j k(D(x, X_j) / h)
    prediction(x) = argmin_a sum_i w_i(x) * d_output(a, y_i)**2

All s_r default to 1. Gaussian k(u)=exp(-u**2/2) is the default;
Epanechnikov k(u)=max(1-u**2, 0) is also available. Kernel constants and
h**(-dim_input) cancel upon normalization. This is not the general robust
loss family in the paper. Bandwidth selection and cross-fitting belong to
the experiment code, not this estimator.

Runtime: Python >=3.10, geomstats==2.8.0, numpy>=1.24,<2.4. PyTorch is optional.
Choose GEOMSTATS_BACKEND=pytorch BEFORE importing any geomstats module to
use Torch CPU/CUDA. The default Geomstats NumPy backend supports CPU only.
This module never changes the selected backend or silently falls back to CPU.

Example (X_train/X_test are lists of factor arrays; Y_train is one array)::

    # For CUDA, set this before any geomstats import in a fresh process:
    import os
    os.environ["GEOMSTATS_BACKEND"] = "pytorch"
    from geomstats.geometry.hypersphere import Hypersphere
    from kernel_regression import KernelFrechetRegressor

    sphere = Hypersphere(dim=2)
    model = KernelFrechetRegressor(
        [sphere, sphere], sphere, bandwidth=0.5, device="cuda"
    ).fit(X_train, Y_train)
    Y_hat = model.predict(X_test)  # float64 CUDA tensor
    # Explicit transfer when needed: Y_hat.cpu().numpy()

The optimizer is Geomstats' AdaptiveGradientDescent, also used internally
by FrechetMean(method="adaptive"). Calling it directly preserves weights
on S^1, where Geomstats 2.8's FrechetMean factory selects an unweighted solver.
Stationarity identifies the desired Frechet mean under suitable geodesic
convexity and uniqueness assumptions. Global optimality is not certified
on arbitrary manifolds. GPU support also requires the supplied
manifold's metric operations to support the PyTorch device. Manifolds that
store metric tensors (e.g. Hyperboloid's Minkowski matrix) must themselves be
constructed inside ``with torch.device("cuda"):`` when used on CUDA.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from numbers import Integral, Real
from typing import TYPE_CHECKING, Iterator, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

import geomstats.backend as gs
from geomstats.geometry.manifold import Manifold
from geomstats.learning.frechet_mean import AdaptiveGradientDescent

if TYPE_CHECKING:
    import torch

Array: TypeAlias = "NDArray[np.float64] | torch.Tensor"
KernelName: TypeAlias = Literal["gaussian", "epanechnikov"]

__all__ = ["KernelFrechetRegressor", "FrechetConvergenceError"]


class FrechetConvergenceError(RuntimeError):
    """A query's weighted mean failed its numerical convergence checks."""


class KernelFrechetRegressor:
    """Local constant regression from a product manifold to a manifold.

    Parameters
    ----------
    input_spaces : sequence of equipped geomstats Manifold objects
        Ordered, nonempty list of input factors. Factor r has data shape
        (n_samples, *input_spaces[r].shape). Even one factor uses a list.
    output_space : equipped geomstats Manifold
        Response manifold, with dist, log, exp and squared_norm operations.
    bandwidth : float
        Fixed, finite, strictly positive h.
    kernel : {"gaussian", "epanechnikov"}, default="gaussian"
        Nonnegative radial smoothing kernel.
    input_scales : sequence of float or None, default=None
        Fixed positive scales s_r; None uses the standard product distance.
        Scales are never estimated internally from the data.
    max_iter : int, default=200
        Maximum optimizer iterations per query.
    tol : float, default=1e-6
        Upper bound on ||sum_i w_i Log_prediction(y_i)|| at convergence.
    device : str, default="cpu"
        "cpu", "cuda" or "cuda:N". CUDA requires the PyTorch backend.
    batch_size : int, default=128
        Queries per distance/kernel batch; temporary distances take O(B*n)
        memory. Weighted means are optimized separately for each query.

    Notes
    -----
    NumPy arrays and (with the PyTorch backend) tensors are accepted; the
    active backend determines the return type. All calculations use float64.
    Torch inputs are detached: this estimator is not an autograd layer.
    Training arrays are copied. Invalid points are rejected, never projected.
    An empty kernel neighborhood or failed convergence raises an exception.
    A node with no parents should be fitted by a separate unconditional mean.

    Attributes
    ----------
    n_samples_fit_ : int
        Number of training observations after a successful fit.
    last_gradient_norms_ : array or None
        Stationarity residuals from the last successful prediction call.
        Cleared on fit and at the start of predict; same device as predictions.
    """

    def __init__(
        self,
        input_spaces: Sequence[Manifold],
        output_space: Manifold,
        bandwidth: float,
        *,
        kernel: KernelName = "gaussian",
        input_scales: Sequence[float] | None = None,
        max_iter: int = 200,
        tol: float = 1e-6,
        device: str = "cpu",
        batch_size: int = 128,
    ) -> None:
        if not isinstance(input_spaces, Sequence) or not input_spaces:
            raise ValueError("input_spaces must be a nonempty sequence of manifolds.")
        self.input_spaces = tuple(input_spaces)
        self.output_space = output_space
        for r, space in enumerate(self.input_spaces):
            self._validate_space(space, f"input_spaces[{r}]", ("dist",))
        self._validate_space(
            output_space, "output_space", ("dist", "log", "exp", "squared_norm")
        )
        self.bandwidth = self._positive_real(bandwidth, "bandwidth")
        self.tol = self._positive_real(tol, "tol")
        self.max_iter = self._positive_int(max_iter, "max_iter")
        self.batch_size = self._positive_int(batch_size, "batch_size")
        if kernel not in ("gaussian", "epanechnikov"):
            raise ValueError("kernel must be 'gaussian' or 'epanechnikov'.")
        self.kernel = kernel
        if input_scales is None:
            self.input_scales = (1.0,) * len(self.input_spaces)
        else:
            if len(input_scales) != len(self.input_spaces):
                raise ValueError("input_scales must have one entry per input factor.")
            self.input_scales = tuple(
                self._positive_real(s, f"input_scales[{r}]")
                for r, s in enumerate(input_scales)
            )
        self.backend_ = gs.__name__.rsplit(".", 1)[-1]
        self._torch = None
        if not isinstance(device, str):
            raise TypeError("device must be a string: 'cpu', 'cuda' or 'cuda:N'.")
        if self.backend_ == "pytorch":
            import torch

            self._torch = torch
            selected = torch.device(device)
            if selected.type not in ("cpu", "cuda"):
                raise ValueError("Only CPU and CUDA devices are supported.")
            if selected.type == "cuda":
                if not torch.cuda.is_available():
                    raise ValueError("CUDA was requested but is not available.")
                index = (
                    torch.cuda.current_device()
                    if selected.index is None else selected.index
                )
                if index >= torch.cuda.device_count():
                    raise ValueError(f"CUDA device index {index} is unavailable.")
                selected = torch.device("cuda", index)
            self.device_ = str(selected)
        elif self.backend_ == "numpy":
            if device != "cpu":
                raise ValueError(
                    "CUDA requires GEOMSTATS_BACKEND=pytorch before any geomstats "
                    "import. Restart the process with that environment variable."
                )
            self.device_ = "cpu"
        else:
            raise ValueError("Supported Geomstats backends are numpy and pytorch.")
        self.last_gradient_norms_: Array | None = None

    @staticmethod
    def _positive_real(value: float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real scalar.")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and strictly positive.")
        return float(value)

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
        return int(value)

    @staticmethod
    def _validate_space(space: Manifold, name: str, methods: tuple[str, ...]) -> None:
        if not isinstance(space, Manifold):
            raise TypeError(f"{name} must be a Geomstats Manifold.")
        metric = getattr(space, "metric", None)
        if any(not callable(getattr(metric, method, None)) for method in methods):
            raise TypeError(f"{name} needs an equipped metric with {methods}.")

    @contextmanager
    def _context(self) -> Iterator[None]:
        if self._torch is None:
            yield
        else:
            # Geomstats creates coefficient/constraint tensors internally.
            # A scoped device context places those on the data's device too.
            with self._torch.no_grad(), self._torch.device(self.device_):
                yield

    def _array(self, value: Array, name: str) -> Array:
        if self._torch is not None:
            result = self._torch.as_tensor(value, device=self.device_)
            if result.is_complex():
                raise ValueError(f"{name} must contain real coordinates.")
            return result.detach().to(dtype=self._torch.float64)
        if hasattr(value, "detach"):
            raise TypeError(f"{name} is a Torch tensor; select the PyTorch backend.")
        result = np.asarray(value)
        if np.iscomplexobj(result):
            raise ValueError(f"{name} must contain real coordinates.")
        return np.asarray(result, dtype=np.float64)

    def _finite(self, value: Array) -> bool:
        if self._torch is not None:
            return bool(self._torch.isfinite(value).all())
        return bool(np.isfinite(value).all())

    def _points(self, value: Array, space: Manifold, name: str) -> Array:
        result = self._array(value, name)
        if result.ndim != len(space.shape) + 1 or tuple(result.shape[1:]) != space.shape:
            raise ValueError(
                f"{name} must have shape (n_samples, *{space.shape}); "
                f"got {result.shape}."
            )
        if not self._finite(result):
            raise ValueError(f"{name} contains nonfinite coordinates.")
        if result.shape[0] and not bool(gs.all(space.belongs(result))):
            raise ValueError(f"{name} contains points outside its manifold.")
        return result

    def _inputs(self, X: Sequence[Array]) -> tuple[Array, ...]:
        if not isinstance(X, (list, tuple)) or len(X) != len(self.input_spaces):
            raise ValueError("X must be a list/tuple with one array per input factor.")
        result = tuple(
            self._points(x, space, f"X[{r}]")
            for r, (x, space) in enumerate(zip(X, self.input_spaces))
        )
        if len({x.shape[0] for x in result}) != 1:
            raise ValueError("All input factors must have the same sample count.")
        return result

    def fit(self, X: Sequence[Array], y: Array) -> KernelFrechetRegressor:
        """Validate and copy training observations; return self.

        X[r] has shape (n_train, *input_spaces[r].shape).
        y has shape (n_train, *output_space.shape). n_train must be positive.
        """
        with self._context():
            inputs = self._inputs(X)
            outputs = self._points(y, self.output_space, "y")
            n = outputs.shape[0]
            if n == 0 or inputs[0].shape[0] != n:
                raise ValueError("X and y must have the same positive sample count.")
            self._X = tuple(gs.copy(x) for x in inputs)
            self._y = gs.copy(outputs)
            self.n_samples_fit_ = n
            self.last_gradient_norms_ = None
        return self

    def _weights(self, X: tuple[Array, ...], start: int) -> Array:
        sq_dist = gs.zeros((X[0].shape[0], self.n_samples_fit_), dtype=gs.float64)
        for x, train, space, scale in zip(
            X, self._X, self.input_spaces, self.input_scales
        ):
            # Geomstats 2.8's repeat_out does not implement full broadcasting
            # of two different batch shapes. Supply equally shaped batches.
            left, right = gs.broadcast_arrays(x[:, None, ...], train[None, ...])
            flat_shape = (-1,) + space.shape
            distance = space.metric.dist(
                gs.reshape(left, flat_shape), gs.reshape(right, flat_shape)
            )
            distance = gs.reshape(distance, sq_dist.shape)
            if not self._finite(distance) or bool(gs.any(distance < 0)):
                raise ValueError("Input metric returned nonfinite or negative distances.")
            sq_dist = sq_dist + (distance / scale) ** 2
        if not self._finite(sq_dist):
            raise ValueError("Squared product distances overflowed; check input scales.")
        # Subtract before division: Gaussian weights stay defined even when
        # every unnormalized kernel value would underflow to zero.
        errstate = (
            np.errstate(over="ignore", under="ignore")
            if self._torch is None else nullcontext()
        )
        with errstate:
            if self.kernel == "gaussian":
                centered = sq_dist - gs.amin(sq_dist, axis=1)[:, None]
                weights = gs.exp(-0.5 * (centered / self.bandwidth) / self.bandwidth)
            else:
                weights = gs.maximum(1.0 - (sq_dist / self.bandwidth) / self.bandwidth, 0.0)
        totals = gs.sum(weights, axis=1)
        if bool(gs.any(totals <= 0)):
            indices = [start + i for i in range(len(totals)) if float(totals[i]) <= 0]
            raise ValueError(f"Zero kernel mass for query indices {indices}; increase bandwidth.")
        return weights / totals[:, None]

    def _mean(self, weights: Array, index: int) -> tuple[Array, Array]:
        # Zero-weight responses must not enter Log computations (cut loci can
        # otherwise produce NaN even though their contribution should be zero).
        positive = weights > 0
        points, weights = self._y[positive], weights[positive]
        initial = points[int(gs.argmax(weights))]
        solver = AdaptiveGradientDescent(
            max_iter=self.max_iter, epsilon=self.tol, init_point=initial
        )
        mean = solver.minimize(self.output_space, points, weights=weights)
        if not self._finite(mean) or not bool(gs.all(self.output_space.belongs(mean))):
            raise FrechetConvergenceError(f"Query {index}: invalid Frechet mean.")
        metric = self.output_space.metric
        logs = metric.log(point=points, base_point=mean)
        log_norms_squared = metric.squared_norm(logs, base_point=mean)
        if not self._finite(log_norms_squared) or bool(gs.any(log_norms_squared < -1e-12)):
            raise FrechetConvergenceError(f"Query {index}: invalid squared Log norm.")
        # Minkowski computations can give tiny negative squared norms at zero.
        log_lengths = gs.sqrt(gs.maximum(log_norms_squared, 0.0))
        distances = metric.dist(points, mean)
        if not self._finite(logs) or not bool(
            gs.allclose(log_lengths, distances, rtol=1e-5, atol=1e-7)
        ):
            raise FrechetConvergenceError(
                f"Query {index}: Log map is inconsistent with distance; "
                "check cut-locus/antipodal responses and metric compatibility."
            )
        broadcast_weights = gs.reshape(weights, (-1,) + (1,) * len(self.output_space.shape))
        tangent = gs.sum(broadcast_weights * logs, axis=0) / gs.sum(weights)
        norm_squared = metric.squared_norm(tangent, base_point=mean)
        if not self._finite(norm_squared) or float(norm_squared) < -1e-12:
            raise FrechetConvergenceError(f"Query {index}: invalid squared gradient norm.")
        residual = gs.sqrt(gs.maximum(norm_squared, 0.0))
        if not self._finite(residual) or float(residual) > self.tol:
            raise FrechetConvergenceError(
                f"Query {index}: gradient norm {float(residual):.6g} exceeds "
                f"tol={self.tol:.6g} after at most {self.max_iter} iterations."
            )
        return mean, residual

    def predict(self, X: Sequence[Array]) -> Array:
        """Return shape (n_query, *output_space.shape) on the selected device.

        The complete call fails if any query has zero kernel mass or an
        unconverged mean. No partially filled prediction array is returned.
        """
        self.last_gradient_norms_ = None
        if not hasattr(self, "_X"):
            raise RuntimeError("Call fit before predict.")
        with self._context():
            inputs = self._inputs(X)
            n = inputs[0].shape[0]
            predictions, residuals = [], []
            for start in range(0, n, self.batch_size):
                batch = tuple(x[start : start + self.batch_size] for x in inputs)
                weights = self._weights(batch, start)
                for i in range(weights.shape[0]):
                    mean, residual = self._mean(weights[i], start + i)
                    predictions.append(mean)
                    residuals.append(residual)
            result = (
                gs.stack(predictions) if n
                else gs.empty((0,) + self.output_space.shape, dtype=gs.float64)
            )
            self.last_gradient_norms_ = (
                gs.stack(residuals) if n else gs.empty((0,), dtype=gs.float64)
            )
            return result
