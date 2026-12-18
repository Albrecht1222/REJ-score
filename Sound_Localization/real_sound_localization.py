"""Compare Full REJ, KCDC and Huang's CV likelihood on virtual sound localization data."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from Ablation_Study.syn_s2_common import Row, write_csv, write_json
from real_data_baselines import huang, kcdc

from . import data, geometry, models, reporting, scoring
from .data import ROOT, BlockPair, Dataset
from .models import TrainingSample

DEFAULT_OUTPUT = Path("outputs/real_sound_localization")
EXPERIMENT_OUTPUT_FILES = frozenset({
    "summary.csv", "primary_error_rate.pdf", "block_error_rate.pdf",
    "input_audit.csv", "block_pairs.csv", "direction_scores.csv", "local_components.csv",
    "fit_diagnostics.csv", "block_by_listener.csv", "paired_comparisons.csv", "run_config.json",
    "primary_direction.pdf", "block_direction.pdf",
    # Prior PNG exports are also managed when cleaning a reused compact output directory.
    "primary_error_rate.png", "block_error_rate.png", "primary_direction.png", "block_direction.png",
})


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", choices=("primary", "blocks", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Write results here, replacing files with the same names (default: %(default)s).")
    parser.add_argument("--workers", type=int, default=12,
                        help="Maximum number of training block pairs to score in parallel (default: %(default)s).")
    parser.add_argument("--details", action="store_true",
                        help="Export full tables, diagnostics, configuration and figures. "
                             "By default, keep only the current error summary and error-rate plots "
                             "and remove obsolete sound-localization outputs.")
    parser.add_argument("--diagnostic", action="store_true",
                        help="Score the first selected listener and/or block pair with the full training data.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    if args.diagnostic and args.output_dir.resolve() == DEFAULT_OUTPUT.resolve():
        parser.error("--diagnostic requires a separate --output-dir")
    return args


def _configuration(
    args: argparse.Namespace, dataset: Dataset, primary_ids: list[str], block_ids: list[str],
    block_workers: int,
) -> dict[str, object]:
    return dict(
        experiment="real_sound_localization", methods=scoring.METHODS,
        command=list(sys.orig_argv), analysis=args.analysis, diagnostic=args.diagnostic,
        workers=args.workers, block_workers=block_workers,
        scoring_units=dict(primary=primary_ids, blocks=block_ids),
        inputs=dict(manifest=data.MANIFEST.relative_to(ROOT).as_posix(), num_files=len(dataset.files)),
        versions={name: version(name) for name in ("numpy", "scipy", "matplotlib", "geomstats")},
        python=platform.python_version(), platform=platform.platform(),
        dtype="float64", blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
        split_seed=data.SEED, cv_folds=data.N_FOLDS,
        bootstrap=dict(generator="PCG64", seed=data.SEED, samples=reporting.BOOTSTRAP_REPS,
                       quantiles=reporting.CI_QUANTILES, percentile_method="linear",
                       stratification=list(data.GROUPS),
                       executed=bool(primary_ids and not args.diagnostic)),
        rej=dict(kernel="Gaussian geodesic", bandwidth_multipliers=models.BANDWIDTH_MULTIPLIERS,
                 bandwidth_tie_tolerance=models.BANDWIDTH_TIE_TOL,
                 gradient_tolerance=geometry.MEAN_GRADIENT_TOL, mean_max_iter=geometry.MEAN_MAX_ITER,
                 euclidean_start_tolerance=geometry.EUCLIDEAN_START_TOL,
                 mean_objective_tolerance=geometry.MEAN_OBJECTIVE_TOL,
                 mean_separation_tolerance=geometry.MEAN_SEPARATION_TOL,
                 cut_locus_margin=geometry.CUT_MARGIN,
                 jacobian_small_angle=scoring.JACOBIAN_SMALL_ANGLE, base=geometry.BASE.tolist(),
                 basis=[[1., 0.], [0., 1.], [0., 0.]],
                 entropy_knn_convention="radius", primary_k=scoring.PRIMARY_K, block_k=scoring.BLOCK_K,
                 full_jacobian_weight=1, common_edge_penalty="omitted",
                 score_tie_tolerance=scoring.REJ_TOL),
        cv_likelihood=dict(method=huang.CV_LIKELIHOOD, width_factor=huang.WIDTH_FACTOR,
                           alpha=huang.ALPHA, gamma=huang.GAMMA, block_dimension=3,
                           center_on="training trials", relative_tie_tolerance=huang.REL_TOL),
        kcdc=dict(method=scoring.KCDC, kernel="Gaussian chordal", eta=kcdc.ETA,
                  negative_squared_norm_tolerance=kcdc.NEGATIVE_TOL,
                  score_tie_tolerance=kcdc.SCORE_TOL, variance_ddof=0),
    )


def _fit(sample: TrainingSample, diagnostics: list[Row]) -> tuple[
    dict[str, geometry.MeanResult | models.KernelFit],
    tuple[models.KCDCModel | str, models.KCDCModel | str],
    models.HuangPair | str,
]:
    embeddings = models.fit_kcdc(sample, diagnostics)
    rej = models.fit_rej(sample, diagnostics)
    return rej, embeddings, models.fit_huang(sample, diagnostics)


def _score_block_pair(pair: BlockPair, *, block_k: int) -> tuple[list[Row], list[Row], list[Row]]:
    diagnostics: list[Row] = []
    sample = models.training_sample((pair.fit,))
    rej, embeddings, cv = _fit(sample, diagnostics)
    scores, components = scoring.score_unit(
        pair.score, pair.pair_id, sample, rej, embeddings, cv, diagnostics, block_k,
    )
    return scores, components, diagnostics


def _block_results(
    pairs: tuple[BlockPair, ...], workers: int,
) -> Iterator[tuple[list[Row], list[Row], list[Row]]]:
    score_pair = partial(_score_block_pair, block_k=scoring.BLOCK_K)
    if workers <= 1:
        yield from map(score_pair, pairs)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Preserve the frozen pair order even if later pairs finish first.
        yield from pool.map(score_pair, pairs)


def _verify_keys(
    rows: list[Row], columns: tuple[str, ...], expected: set[tuple],
) -> None:
    keys = {tuple(row[column] for column in columns) for row in rows}
    if len(keys) != len(rows) or keys != expected:
        raise RuntimeError(f"Incomplete or duplicate result keys for {columns}")


def run(args: argparse.Namespace) -> None:
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staged = Path(directory)
        _write_results(args, staged)
        # Detailed runs publish their configuration after all other files.
        files = sorted(staged.iterdir(), key=lambda path: path.name == "run_config.json")
        for path in files:
            path.replace(output / path.name)
        if not args.details:
            for name in EXPERIMENT_OUTPUT_FILES.difference(path.name for path in files):
                stale = output / name
                if stale.is_file():
                    stale.unlink(missing_ok=True)
    print(f"Results written to {output}", flush=True)


def _write_results(args: argparse.Namespace, output: Path) -> None:
    dataset = data.load_dataset()
    primary = dataset.holdout if args.analysis in ("primary", "all") else ()
    blocks = dataset.pairs if args.analysis in ("blocks", "all") else ()
    if args.diagnostic:
        primary, blocks = primary[:1], blocks[:1]
    primary_ids = [f"{row.group}/{row.listener_id}" for row in primary]
    block_ids = [pair.pair_id for pair in blocks]
    block_workers = min(args.workers, len(blocks))

    directions: list[Row] = []
    components: list[Row] = []
    diagnostics: list[Row] = []
    if primary:
        print("Primary: fitting on 12 development listeners", flush=True)
        sample = models.training_sample(dataset.development, dataset.inner_folds)
        rej, embeddings, cv = _fit(sample, diagnostics)
        for record, unit_id in zip(primary, primary_ids):
            scores, local = scoring.score_unit(record, unit_id, sample, rej, embeddings, cv, diagnostics,
                                               scoring.PRIMARY_K)
            directions.extend(scores)
            components.extend(local)
        print(f"Primary: scored {len(primary)} held-out listener(s)", flush=True)
    if blocks:
        print(f"Blocks: scoring {len(blocks)} pair(s) with {block_workers} worker(s)", flush=True)
    block_results = _block_results(blocks, block_workers)
    for index, (pair, (scores, local, fit_rows)) in enumerate(zip(blocks, block_results, strict=True), 1):
        directions.extend(scores)
        components.extend(local)
        diagnostics.extend(fit_rows)
        print(f"Blocks: completed {index}/{len(blocks)} ({pair.pair_id})", flush=True)

    scope = (("primary", primary_ids, scoring.PRIMARY_K), ("blocks", block_ids, scoring.BLOCK_K))
    direction_keys = {
        (phase, unit, method, k if method == scoring.FULL_REJ else None)
        for phase, units, k in scope for unit in units for method in scoring.METHODS
    }
    local_keys = {(phase, unit, node, k) for phase, units, k in scope for unit in units for node in models.NODES}
    _verify_keys(directions, ("phase", "unit_id", "method", "k"), direction_keys)
    _verify_keys(components, ("phase", "unit_id", "node", "k"), local_keys)

    summary, by_listener, paired = reporting.summarize(directions, args.diagnostic)
    errors = reporting.error_summary(summary)
    reporting.plot_error_rates(errors, output)
    if not args.details:
        write_csv(output / "summary.csv", errors)
        return

    write_csv(output / "input_audit.csv", reporting.input_audit(dataset))
    write_csv(output / "block_pairs.csv", reporting.block_pair_rows(dataset))
    for name, rows in (
        ("direction_scores", directions), ("local_components", components),
        ("fit_diagnostics", diagnostics), ("summary", summary),
        ("block_by_listener", by_listener), ("paired_comparisons", paired),
    ):
        if rows:
            write_csv(output / f"{name}.csv", rows)
    if primary:
        reporting.plot_primary(directions, output)
    reporting.plot_blocks(by_listener, output)
    write_json(output / "run_config.json",
               _configuration(args, dataset, primary_ids, block_ids, block_workers))


def main() -> None:
    args = _arguments()
    try:
        run(args)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
