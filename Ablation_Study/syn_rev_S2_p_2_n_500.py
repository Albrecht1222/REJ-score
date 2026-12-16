"""Compare the two edge directions on paired, two-cap S² data."""

from __future__ import annotations

import logging
import sys
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Iterator

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.random import Generator, PCG64
from scipy.optimize import brentq

from . import syn_s2_common as common
from .syn_s2_common import (
    PROJECT_ROOT, Components, Config, ExperimentFailure, FloatArray, Fold, IndexArray, LocalSet, Row,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

EXPERIMENT = "syn_rev_S2_p_2_n_500"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXPERIMENT
DEFAULT_CONFIG = Config(p=2, max_indegree=1, first_seed=2026112001, plot_seed=2026113001)
RADIAL_ORDER, AZIMUTH_COUNT = 64, 256
CAP_RADIUS = .08
FORWARD_GENERATED = "forward_generated"
REVERSIBLE = "reversible"

X_ROOT: LocalSet = (0, ())
Y_GIVEN_X: LocalSet = (1, (0,))
Y_ROOT: LocalSet = (1, ())
X_GIVEN_Y: LocalSet = (0, (1,))
FORWARD_GRAPH = (X_ROOT, Y_GIVEN_X)
REVERSE_GRAPH = (Y_ROOT, X_GIVEN_Y)
LOCAL_SETS = FORWARD_GRAPH + REVERSE_GRAPH
LOCAL_NAMES = dict(zip(LOCAL_SETS, ("x_root", "y_given_x", "y_root", "x_given_y")))
METHODS = {"full_rej": "Full REJ", "no_jacobian": "No Jacobian"}
MECHANISMS = {"oracle": "Known mechanism", "kernel_frechet": "Kernel Fréchet regression"}

SUMMARY_FIELDS = (
    "scenario_id", "mechanism", "method", "truth_status", "n_simulations", "d_median",
    "forward_rate", "reverse_rate",
)

GroupKey = tuple[str, str, str]
UnitKey = tuple[str, int]


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    a: float
    b: float
    eta: float
    truth_status: str
    radius: float = CAP_RADIUS


SCENARIOS = (
    Scenario("S1", .65, .18, .35, FORWARD_GENERATED),
    Scenario("S2", .18, .65, .35, FORWARD_GENERATED),
    Scenario("S3", .65, .18, 0., REVERSIBLE),
)


@dataclass(frozen=True)
class BaseDraws:
    labels: IndexArray
    x_uniform: FloatArray
    x_azimuth: FloatArray
    y_uniform: FloatArray
    y_azimuth: FloatArray


@dataclass(frozen=True)
class PopulationReference:
    t_x: float
    info_target: float
    j_x_root: float
    j_y_root: float

    def direction_gap(self, method: str) -> float:
        if method == "full_rej":
            return self.info_target
        return self.info_target + (self.j_y_root - self.j_x_root)


def base_draws(config: Config, simulation_id: int) -> BaseDraws:
    label_rng, x_rng, y_rng = (
        Generator(PCG64(stream)) for stream in common.random_streams(config, simulation_id)[:3]
    )
    return BaseDraws(
        np.where(label_rng.random(config.n) < .5, -1, 1),
        x_rng.random(config.n), 2 * np.pi * x_rng.random(config.n),
        y_rng.random(config.n), 2 * np.pi * y_rng.random(config.n),
    )


def meridian(t: float | FloatArray) -> FloatArray:
    return np.stack((np.sin(t), np.zeros_like(t), np.cos(t)), axis=-1)


def cap_points(t: FloatArray, radius: FloatArray, azimuth: FloatArray) -> FloatArray:
    """Apply the exponential map to the polar perturbation at s(t)."""
    t, radius, azimuth = np.broadcast_arrays(t, radius, azimuth)
    radial_sin, radial_cos = np.sin(radius), np.cos(radius)
    meridian_step = radial_sin * np.cos(azimuth)
    return np.stack((
        np.sin(t) * radial_cos + np.cos(t) * meridian_step,
        radial_sin * np.sin(azimuth),
        np.cos(t) * radial_cos - np.sin(t) * meridian_step,
    ), axis=-1)


def cap_labels(observed: FloatArray, offset: float) -> IndexArray:
    # On S², larger cosine means the center is closer. The two caps are disjoint.
    return np.where(observed @ meridian(offset) > observed @ meridian(-offset), 1, -1)


def generate_observations(scenario: Scenario, draws: BaseDraws) -> FloatArray:
    t_x = draws.x_uniform
    if scenario.eta:
        v = draws.labels * scenario.eta
        t_x = 2 * t_x / (1 - v + np.sqrt((1 - v)**2 + 4 * v * t_x))
    x = cap_points(draws.labels * scenario.a, scenario.radius * np.sqrt(t_x), draws.x_azimuth)
    y = cap_points(cap_labels(x, scenario.a) * scenario.b,
                   scenario.radius * np.sqrt(draws.y_uniform), draws.y_azimuth)
    return np.stack((x, y), axis=1)


def population_reference(config: Config, scenario: Scenario, radial_order: int = RADIAL_ORDER,
                         azimuth_count: int = AZIMUTH_COUNT) -> PopulationReference:
    nodes, weights = leggauss(radial_order)
    labels = np.array([-1., 1.])[:, None, None]
    radius = scenario.radius * np.sqrt((nodes + 1) / 2)[None, :, None]
    azimuth = 2 * np.pi * np.arange(azimuth_count)[None, None, :] / azimuth_count
    x = cap_points(labels * scenario.a, radius, azimuth)
    y = cap_points(labels * scenario.b, radius, azimuth)
    y_weights = weights[None, :, None] / (4 * azimuth_count)
    x_weights = y_weights * (1 + labels * scenario.eta * nodes[None, :, None])

    def distances(points: FloatArray, center: FloatArray) -> FloatArray:
        return np.arctan2(np.linalg.norm(np.cross(center, points), axis=-1), points @ center)

    def stationary(t: float) -> float:
        theta = distances(x, meridian(t))
        tangent = np.array([np.cos(t), 0., -np.sin(t)])
        return float(np.sum(x_weights * (x @ tangent) / np.sinc(theta / np.pi)))

    bound = scenario.a + scenario.radius
    t_x = brentq(stationary, -bound, bound, xtol=1e-14) if scenario.eta else 0.
    density_shift = scenario.eta * nodes
    info_target = float(weights @ ((1 + density_shift) * np.log1p(density_shift)) / 2)
    j_x_root = float(np.sum(x_weights * common.log_jacobian(distances(x, meridian(t_x)), config)))
    j_y_root = float(np.sum(y_weights * common.log_jacobian(distances(y, meridian(0.)), config)))
    return PopulationReference(t_x, info_target, j_x_root, j_y_root)


def oracle_components(config: Config, scenario: Scenario, reference: PopulationReference,
                      observations: FloatArray, folds: tuple[Fold, ...]) -> dict[LocalSet, Components]:
    space = common.sphere(config)
    measured = common.device_array(observations, config)
    offsets = (scenario.a, scenario.b)
    roots = (meridian(reference.t_x), np.asarray(config.base))
    components = {}
    for node, parents in LOCAL_SETS:
        fold_values = []
        for fold_id, fold in enumerate(folds, 1):
            try:
                if parents:
                    parent, = parents
                    labels = cap_labels(observations[fold.eval, parent], offsets[parent])
                    prediction = meridian(labels * offsets[node])
                else:
                    prediction = np.broadcast_to(roots[node], (len(fold.eval), 3)).copy()
                observed = measured[common.device_indices(fold.eval, config), node]
                residual, theta = common.residuals(
                    space, common.device_array(prediction, config), observed, config)
                h = common.knn_entropy(residual, config.entropy_k)
                j = float(common.log_jacobian(theta, config).mean())
                if not np.isfinite([h, j]).all():
                    raise ValueError("Nonfinite fold entropy or log Jacobian.")
                fold_values.append((h, j))
            except Exception as exc:
                raise ExperimentFailure(exc, node=node + 1, parents=[p + 1 for p in parents],
                                        fold=fold_id) from exc
        h, j = np.average(fold_values, axis=0, weights=[len(fold.eval) for fold in folds])
        components[(node, parents)] = Components(float(h), float(j))
    return components


def fit_kernel_components(
    config: Config, simulation_id: int, observations: FloatArray, folds: tuple[Fold, ...],
    log: logging.Logger, pool: ProcessPoolExecutor | None,
) -> tuple[list[Row], dict[LocalSet, Components]]:
    fold_rows, _, components = common.fit_local_sets(
        config, simulation_id, LOCAL_SETS, common.device_array(observations, config), folds, log, pool)
    return fold_rows, components


def classify_direction(d: float, tolerance: float) -> str:
    if not np.isfinite(d):
        raise ValueError("Direction score difference is nonfinite.")
    if d > tolerance:
        return "forward"
    if d < -tolerance:
        return "reverse"
    return "tie"


def direction_rows(
    config: Config, scenario: Scenario, reference: PopulationReference,
    simulation_id: int, mechanism: str, components: dict[LocalSet, Components],
) -> list[Row]:
    metadata = dict(scenario_id=scenario.scenario_id, simulation_id=simulation_id,
                    seed=config.seed(simulation_id), n=config.n, a=scenario.a, b=scenario.b,
                    radius=scenario.radius, eta=scenario.eta,
                    truth_status=scenario.truth_status, mechanism=mechanism)
    local_fields = {}
    for key, name in LOCAL_NAMES.items():
        local_fields[f"h_{name}"] = components[key].entropy
        local_fields[f"j_{name}"] = components[key].mean_log_jacobian
    delta_j_root = components[Y_ROOT].mean_log_jacobian - components[X_ROOT].mean_log_jacobian
    delta_j_conditional = (components[X_GIVEN_Y].mean_log_jacobian
                           - components[Y_GIVEN_X].mean_log_jacobian)
    rows = []
    for method, shared_name in METHODS.items():
        forward, reverse = (
            sum(common.local_score(components[key], len(key[1]), shared_name, config) for key in graph)
            for graph in (FORWARD_GRAPH, REVERSE_GRAPH)
        )
        d = reverse - forward
        decision = classify_direction(d, config.score_tie_tol)
        is_error = int(decision == "reverse") if scenario.truth_status == FORWARD_GENERATED else None
        rows.append(dict(
            **metadata, method=method, **local_fields,
            delta_j_root=delta_j_root, delta_j_conditional=delta_j_conditional,
            score_forward=forward, score_reverse=reverse, d=d, info_target=reference.info_target,
            decision=decision, is_error=is_error,
        ))
    return rows


def group_scores(rows: list[Row]) -> dict[GroupKey, dict[int, Row]]:
    groups: dict[GroupKey, dict[int, Row]] = {}
    for row in rows:
        group = (str(row["scenario_id"]), str(row["mechanism"]), str(row["method"]))
        simulation_id = int(row["simulation_id"])
        repeats = groups.setdefault(group, {})
        if simulation_id in repeats:
            raise ValueError(f"Duplicate direction score for {group}, simulation {simulation_id}.")
        repeats[simulation_id] = row
    return groups


def summarize(groups: dict[GroupKey, dict[int, Row]],
              references: dict[str, PopulationReference]) -> list[Row]:
    summary = []
    for scenario in SCENARIOS:
        scenario_id = scenario.scenario_id
        reference = references[scenario_id]
        for mechanism in MECHANISMS:
            full = groups.get((scenario_id, mechanism, "full_rej"), {})
            no_jacobian = groups.get((scenario_id, mechanism, "no_jacobian"), {})
            if full.keys() != no_jacobian.keys():
                raise ValueError(f"Unpaired direction scores in {scenario_id}, {mechanism}.")
            for method, repeats in zip(METHODS, (full, no_jacobian)):
                if repeats:
                    summary.append(summary_row(scenario, mechanism, method, reference, repeats, no_jacobian))
    return summary


def summary_row(scenario: Scenario, mechanism: str, method: str, reference: PopulationReference,
                repeats: dict[int, Row], no_jacobian: dict[int, Row]) -> Row:
    simulation_ids = sorted(repeats)
    rows = [repeats[i] for i in simulation_ids]
    scores = np.asarray([row["d"] for row in rows], dtype=np.float64)
    q1, median, q3 = np.quantile(scores, (.25, .5, .75), method="linear")
    counts = Counter(row["decision"] for row in rows)
    n = len(rows)
    forward, reverse, tie = (counts[label] for label in ("forward", "reverse", "tie"))
    evaluable = scenario.truth_status == FORWARD_GENERATED
    gain = mcse = None
    if evaluable and method == "full_rej":
        paired = np.asarray([
            int(repeats[i]["decision"] == "forward") - int(no_jacobian[i]["decision"] == "forward")
            for i in simulation_ids
        ])
        gain = float(paired.mean())
        mcse = float(paired.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    mean = float(scores.mean())
    error = scores - reference.info_target
    return dict(
        scenario_id=scenario.scenario_id, mechanism=mechanism, method=method,
        truth_status=scenario.truth_status, n_simulations=n,
        info_target=reference.info_target, oracle_population_d=reference.direction_gap(method),
        d_mean=mean, d_median=float(median), d_q1=float(q1), d_q3=float(q3),
        d_sd=float(scores.std(ddof=1)) if n > 1 else None,
        bias_to_info=mean - reference.info_target, rmse_to_info=float(np.sqrt(np.mean(error**2))),
        mean_delta_j_root=float(np.mean([float(row["delta_j_root"]) for row in rows])),
        mean_delta_j_conditional=float(np.mean([float(row["delta_j_conditional"]) for row in rows])),
        n_forward=forward, n_reverse=reverse, n_tie=tie,
        forward_rate=forward/n, reverse_rate=reverse/n, tie_rate=tie/n,
        error_rate=reverse/n if evaluable else None, correct_rate=forward/n if evaluable else None,
        paired_accuracy_gain=gain, paired_gain_mcse=mcse,
    )


def make_boxplot(config: Config, groups: dict[GroupKey, dict[int, Row]],
                 references: dict[str, PopulationReference], *, diagnostic: bool) -> Figure:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    figure = Figure(figsize=(11, 4.8))
    axes = figure.subplots(1, 2, sharey=True)
    figure.subplots_adjust(left=.104, right=.98, bottom=.19, top=.80, wspace=.095)
    rng = Generator(PCG64(config.plot_seed))
    colors = ("#0072B2", "#D55E00")
    target_style = dict(marker="D", markersize=4, markerfacecolor="white", markeredgecolor="#222222",
                        linestyle="none")
    for axis, (mechanism, title) in zip(axes, MECHANISMS.items()):
        axis.set_title(title, fontsize=12, pad=10)
        axis.axhline(0, linestyle="--", color="#606060", linewidth=.85, zorder=1)
        for center, scenario in enumerate(SCENARIOS, 1):
            for method, color, offset in zip(METHODS, colors, (-.20, .20)):
                repeats = groups.get((scenario.scenario_id, mechanism, method), {})
                if not repeats:
                    continue
                d = [float(repeats[i]["d"]) for i in sorted(repeats)]
                position = center + offset
                axis.boxplot(d, positions=[position], widths=.29, whis=1.5,
                             showfliers=False, patch_artist=True, manage_ticks=False,
                             boxprops=dict(facecolor=color, edgecolor=color, alpha=.24),
                             medianprops=dict(color="#222222", linewidth=1.25))
                axis.scatter(position + rng.uniform(-.12, .12, len(d)), d, s=10,
                             color=color, alpha=.43, linewidths=0, zorder=3)
            axis.plot(center, references[scenario.scenario_id].info_target, **target_style, zorder=4)
        axis.set_xticks(range(1, len(SCENARIOS) + 1), [s.scenario_id for s in SCENARIOS])
        axis.set_xlim(.5, len(SCENARIOS) + .5)
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Reverse score − forward score (nats)")
    handles = [Patch(facecolor=color, edgecolor=color, alpha=.35, label=label)
               for color, label in zip(colors, METHODS.values())]
    handles.append(Line2D([], [], label=r"Information target $I_\eta$", **target_style))
    figure.legend(handles=handles, loc="upper center", ncols=3, frameon=False, bbox_to_anchor=(.54, .98))
    prefix = "Diagnostic (partial or reduced run). " if diagnostic else ""
    figure.text(.104, .06, prefix + r"$D>0$ favors $X\to Y$. "
                + fr"Decisions use $\tau$ = {config.score_tie_tol:g} nats. S3 is the reversible control.",
                fontsize=9)
    return figure


def run_configuration(config: Config, runtime: dict[str, str],
                      references: dict[str, PopulationReference]) -> dict[str, object]:
    shared = common.run_configuration(config, runtime, Path(__file__))
    fields = (
        "simulations", "n", "p", "max_indegree", "sphere_dimension", "dtype", "base", "basis",
        "first_seed", "plot_seed", "outer_folds", "inner_folds", "bandwidth_multipliers",
        "bandwidth_tie_tol", "kernel", "max_iter", "tol", "batch_size", "entropy_k",
        "score_tie_tol", "jacobian_small_angle", "cut_locus_margin", "penalty", "backend", "device",
        "rng", "log_base", "entropy", "sha256", "versions", "platform",
    )
    return dict(
        **{field: shared[field] for field in fields}, **runtime, experiment=EXPERIMENT,
        distribution="Two equally weighted spherical caps; conditional tangential disk density "
                     "q_c(u)=q_0(u)[1+c*eta*(2*||u||^2/r^2-1)] for X and q_0 for Y",
        candidate_graphs={"forward": "X -> Y", "reverse": "Y -> X"},
        methods={method: shared["methods"][name] for method, name in METHODS.items()},
        classifications=dict(forward="D > tau", reverse="D < -tau", tie="abs(D) <= tau"),
        seed_streams=["labels", "x_perturbation", "y_perturbation", "cv"],
        scenario_pairing="Common base draws and CV folds for each simulation_id",
        scenarios=[asdict(scenario) for scenario in SCENARIOS],
        quadrature=dict(radial_order=RADIAL_ORDER, azimuth_count=AZIMUTH_COUNT),
        population_references={name: asdict(reference) for name, reference in references.items()},
    )


def folds_digest(folds: tuple[Fold, ...]) -> str:
    indices = [dict(train=fold.train.tolist(), eval=fold.eval.tolist(),
                    inner_eval=[index.tolist() for index in fold.inner_eval]) for fold in folds]
    return sha256(common.json_text(indices).encode("utf-8")).hexdigest()


def checkpoint_path(run_dir: Path, scenario: Scenario, simulation_id: int) -> Path:
    return run_dir / "checkpoints" / f"{scenario.scenario_id}_sim_{simulation_id:03}.json"


def checkpoint_identity(config: Config, scenario: Scenario, simulation_id: int,
                        config_id: str, folds_id: str) -> dict[str, str | int]:
    return dict(scenario_id=scenario.scenario_id, simulation_id=simulation_id,
                seed=config.seed(simulation_id), config_sha256=config_id, folds_sha256=folds_id)


def unit_failure(exc: BaseException, identity: dict[str, str | int], phase: str,
                 mechanism: str | None = None) -> ExperimentFailure:
    context = dict(mechanism=mechanism, node=None, parents=None, fold=None, inner_fold=None)
    if isinstance(exc, ExperimentFailure):
        context.update(exc.context)
    context.update({key: identity[key] for key in ("scenario_id", "simulation_id", "seed")})
    return ExperimentFailure(str(exc), **context, phase=phase)


def load_checkpoint(path: Path, config: Config, scenario: Scenario, reference: PopulationReference,
                    simulation_id: int, identity: dict[str, str | int]) -> list[Row]:
    try:
        checkpoint = common.read_json(path)
        if any(checkpoint.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Checkpoint configuration, seed or folds mismatch: {path.name}")
        rows = checkpoint["rows"]
        if len(rows) != len(MECHANISMS) * len(METHODS):
            raise ValueError(f"Incomplete direction scores: {path.name}")
        expected = []
        for index, mechanism in enumerate(MECHANISMS):
            row = rows[index * len(METHODS)]
            components = {key: Components(row[f"h_{name}"], row[f"j_{name}"])
                          for key, name in LOCAL_NAMES.items()}
            expected.extend(direction_rows(config, scenario, reference, simulation_id, mechanism, components))
        if rows != expected:
            raise ValueError(f"Inconsistent direction scores: {path.name}")
        return rows
    except Exception as exc:
        raise unit_failure(exc, identity, "resume") from exc


def run_unit(config: Config, scenario: Scenario, reference: PopulationReference, simulation_id: int,
             draws: BaseDraws, folds: tuple[Fold, ...], path: Path, identity: dict[str, str | int],
             log: logging.Logger, pool: ProcessPoolExecutor | None) -> list[Row]:
    label = f"{scenario.scenario_id} simulation {simulation_id:03}"
    log.info("%s seed=%d started", label, identity["seed"])
    phase, mechanism = "generation", None
    begin = perf_counter()
    try:
        observations = generate_observations(scenario, draws)
        generated = perf_counter()
        phase, mechanism = "fold scoring", "oracle"
        oracle = oracle_components(config, scenario, reference, observations, folds)
        rows = direction_rows(config, scenario, reference, simulation_id, mechanism, oracle)
        oracle_done = perf_counter()
        mechanism = "kernel_frechet"
        kernel_folds, estimated = fit_kernel_components(config, simulation_id, observations, folds, log, pool)
        rows.extend(direction_rows(config, scenario, reference, simulation_id, mechanism, estimated))
        common.synchronize(config)
        kernel_done = perf_counter()
        phase, mechanism = "checkpoint", None
        common.write_json(path, dict(**identity, rows=rows, kernel_folds=kernel_folds))
    except (Exception, KeyboardInterrupt) as exc:
        raise unit_failure(exc, identity, phase, mechanism) from exc
    log.info("%s saved: generation %.2fs, oracle %.2fs, kernel %.2fs, total %.2fs",
             label, generated - begin, oracle_done - generated,
             kernel_done - oracle_done, perf_counter() - begin)
    return rows


def export_results(config: Config, run_dir: Path, complete: dict[UnitKey, list[Row]],
                   references: dict[str, PopulationReference], diagnostic_plot: bool, *,
                   details: bool = False) -> None:
    expected = {(scenario.scenario_id, i) for scenario in SCENARIOS
                for i in range(1, config.simulations + 1)}
    official = config == replace(DEFAULT_CONFIG, device=config.device) and complete.keys() == expected
    if not complete:
        return

    rows = [row for unit in sorted(complete) for row in complete[unit]]
    groups = group_scores(rows)
    summary = summarize(groups, references)
    if details and not official and not diagnostic_plot:
        return
    figure = make_boxplot(config, groups, references, diagnostic=not official)

    if details:
        prefix = "" if official else "diagnostic_"
        common.write_csv(run_dir / f"{prefix}direction_scores.csv", rows)
        common.write_csv(run_dir / f"{prefix}direction_summary.csv", summary)
    else:
        prefix = ""
        common.write_csv(run_dir / "summary.csv", [
            {field: row[field] for field in SUMMARY_FIELDS} for row in summary
        ])
    figure.savefig(run_dir / f"{prefix}direction_score_gap.pdf", metadata={"CreationDate": None})


@contextmanager
def run_logger(run_dir: Path) -> Iterator[logging.Logger]:
    log = logging.Logger(EXPERIMENT, level=logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    try:
        yield log
    finally:
        for handler in log.handlers:
            handler.close()


def prepare_run(run_dir: Path, resume: bool, settings: dict[str, object]) -> str:
    path = run_dir / "config.json"
    if resume:
        if common.json_text(common.read_json(path)) != common.json_text(settings):
            raise ValueError("Configuration, source, environment or seeds changed; use a new run ID.")
    else:
        run_dir.mkdir()
        (run_dir / "checkpoints").mkdir()
        common.write_json(path, settings)
    return common.digest(path)


def run_batch(config: Config, run_dir: Path, config_id: str, references: dict[str, PopulationReference],
              start: int, stop: int, workers: int, diagnostic_plot: bool, log: logging.Logger, *,
              publish_dir: Path, details: bool) -> int:
    complete: dict[UnitKey, list[Row]] = {}
    total = config.simulations * len(SCENARIOS)
    failure_path = run_dir / "failure.json"
    failure = common.read_json(failure_path) if failure_path.exists() else {}
    previous_context = failure.get("context", {})
    failed_unit = (previous_context.get("scenario_id"), previous_context.get("simulation_id"))
    try:
        folds_by_id = {i: common.cv_splits(config, i) for i in range(1, config.simulations + 1)}
        folds_hashes = {i: folds_digest(folds) for i, folds in folds_by_id.items()}
        for scenario in SCENARIOS:
            scenario_id = scenario.scenario_id
            for simulation_id, folds_id in folds_hashes.items():
                path = checkpoint_path(run_dir, scenario, simulation_id)
                if path.exists():
                    identity = checkpoint_identity(config, scenario, simulation_id, config_id, folds_id)
                    complete[scenario_id, simulation_id] = load_checkpoint(
                        path, config, scenario, references[scenario_id], simulation_id, identity)
        log.info("Verified %d/%d existing checkpoints", len(complete), total)
        pool_context = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
        with pool_context as pool:
            for simulation_id in range(start, stop + 1):
                missing = [scenario for scenario in SCENARIOS
                           if (scenario.scenario_id, simulation_id) not in complete]
                if not missing:
                    continue
                draws = base_draws(config, simulation_id)
                for scenario in missing:
                    scenario_id = scenario.scenario_id
                    identity = checkpoint_identity(config, scenario, simulation_id, config_id,
                                                   folds_hashes[simulation_id])
                    complete[scenario_id, simulation_id] = run_unit(
                        config, scenario, references[scenario_id], simulation_id, draws,
                        folds_by_id[simulation_id], checkpoint_path(run_dir, scenario, simulation_id),
                        identity, log, pool,
                    )
        export_results(config, publish_dir, complete, references, diagnostic_plot, details=details)
        if failed_unit == (None, None) or failed_unit in complete:
            failure_path.unlink(missing_ok=True)
        log.info("%d/%d scenario-simulation units complete", len(complete), total)
        return len(complete)
    except (Exception, KeyboardInterrupt) as exc:
        context = exc.context if isinstance(exc, ExperimentFailure) else {}
        cause = exc
        while isinstance(cause, ExperimentFailure) and cause.__cause__ is not None:
            cause = cause.__cause__
        log.exception("Run stopped after %d/%d completed units: %s", len(complete), total, context)
        common.write_json(failure_path, dict(exception=type(cause).__name__, message=str(exc),
                                             context=context, traceback=traceback.format_exc(),
                                             completed_units=sorted(complete)))
        raise


def run_experiment(config: Config, run_dir: Path, *, start: int = 1, stop: int | None = None,
                   resume: bool = False, diagnostic_plot: bool = False, workers: int = 1,
                   details: bool = False) -> int:
    stop = config.simulations if stop is None else stop
    if not 1 <= start <= stop <= config.simulations:
        raise ValueError("Simulation range must be within the planned IDs.")
    if sys.platform == "win32" and workers > 61:
        raise ValueError("Windows CPU process pools support at most 61 workers.")
    runtime = common.runtime_info(config, workers)
    references = {scenario.scenario_id: population_reference(config, scenario) for scenario in SCENARIOS}
    settings = run_configuration(config, runtime, references)
    with common.staged_run(run_dir, resume=resume, details=details) as (work_dir, publish_dir):
        config_id = prepare_run(work_dir, resume, settings)
        with run_logger(work_dir) as log:
            log.info("Run %s: simulations %03d-%03d, workers=%d, backend=%s, device=%s",
                     run_dir.name, start, stop, workers, config.backend, runtime["actual_device"])
            return run_batch(config, work_dir, config_id, references, start, stop, workers, diagnostic_plot, log,
                             publish_dir=publish_dir, details=details)


def main() -> int:
    args = common.parse_run_args(__doc__)
    run_experiment(replace(DEFAULT_CONFIG, device=args.device), OUTPUT_ROOT / args.run_id,
                   start=args.start, stop=args.stop, resume=args.resume,
                   diagnostic_plot=args.diagnostic_plot, workers=args.workers, details=args.details)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
