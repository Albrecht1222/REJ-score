"""Compare Full REJ, KCDC (parent-set adaptation) and Huang's CV likelihood in the light tunnel."""

from __future__ import annotations

import argparse
import platform
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from threadpoolctl import threadpool_limits

from Ablation_Study.syn_s2_common import Row, write_csv, write_json
from real_data_baselines import huang, kcdc

from . import data, reporting, scoring

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "dataset" / "lt_malus_v1"
DEFAULT_OUTPUT = ROOT / "outputs" / "real_light_tunnel_motor"
NUMERIC_THREADS = 1
CONFIG_FILE = "run_config.json"
OUTPUT_FILES = frozenset({
    CONFIG_FILE, "data_audit.csv", "local_fold_scores.csv", "parent_edits.csv",
    "condition_metrics.csv", "summary.csv", "edit_gaps.pdf", "error_rate.pdf",
    # Include older figures in the existing atomic replacement of managed outputs.
    "edit_gaps.png", "error_rate.png",
})


class ConditionResult(NamedTuple):
    audit: Row
    local_rows: list[Row]
    edit_rows: list[Row]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                        help="directory containing the 12 CSVs (default: dataset/lt_malus_v1)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="results directory (default: outputs/real_light_tunnel_motor)")
    parser.add_argument("--details", action="store_true",
                        help="export the complete tables, diagnostics, and gap plots")
    parser.add_argument("--condition", action="append", choices=data.CONDITIONS,
                        help="condition to score, repeatable (default: all conditions)")
    parser.add_argument("--workers", type=int, default=12,
                        help="maximum number of concurrent conditions (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    return args


def score_condition(condition: str, path: Path) -> ConditionResult:
    with threadpool_limits(limits=NUMERIC_THREADS):
        nodes, audit = data.load_condition(condition, path)
        scores = scoring.fold_scores(condition, nodes)
        edits = reporting.edit_scores(condition, scores)
    return ConditionResult(audit, scores, edits)


def _configuration(args: argparse.Namespace, files: dict[str, Path], output_dir: Path) -> dict:
    return dict(
        experiment="real_light_tunnel_motor", command=list(sys.orig_argv), details=args.details,
        data_dir=str(args.data_dir.resolve()), output_dir=str(output_dir),
        conditions=list(files),
        inputs={condition: dict(path=str(path)) for condition, path in files.items()},
        workers_requested=args.workers, workers_effective=min(args.workers, len(files)),
        numeric_threads_per_worker=NUMERIC_THREADS,
        versions=dict(python=platform.python_version(), **{
            name: version(name)
            for name in ("numpy", "scipy", "matplotlib", "geomstats", "threadpoolctl")
        }),
        platform=platform.platform(),
        dtype="float64", log_base="e", rows_per_condition=data.N_ROWS,
        splits=dict(
            outer_folds=data.OUTER_FOLDS, inner_folds=data.INNER_FOLDS, row_index_base=0,
            outer_rule="consecutive 200-row validation blocks in CSV order",
            inner_rule="numpy.array_split on the sorted outer training indices",
        ),
        input_controls=data.CONTROLS,
        angle_calibration={
            column: dict(range_degrees=data.POT_RANGE_DEG, zero=zero, adc_max=upper)
            for node, (column, zero, upper) in data.SENSORS.items() if node in data.ANGLE_NODES
        },
        rej=dict(
            multipliers=scoring.BANDWIDTH_MULTIPLIERS, bandwidth_tolerance=scoring.BANDWIDTH_TOL,
            cut_locus_tolerance=scoring.CUT_TOL, entropy_k=scoring.ENTROPY_K,
            entropy_radius_convention="1D Kozachenko–Leonenko radius, retain exact ties",
            mean_log_jacobian=0., edge_penalty=reporting.PENALTY, tie_tolerance=reporting.REJ_TOL,
        ),
        kcdc=dict(method=scoring.KCDC_PARENT, eta=kcdc.ETA, score_tie_tolerance=kcdc.SCORE_TOL,
                  negative_squared_norm_tolerance=kcdc.NEGATIVE_TOL,
                  kernel="uncentered Gaussian per node, product over parents",
                  width="positive median distance on outer training rows per node",
                  score="mean of held-out norm variances across folds", variance_ddof=0,
                  empty_parent_score=0., smaller_is_better=True),
        cv_likelihood=dict(
            method=huang.CV_LIKELIHOOD, width_factor=huang.WIDTH_FACTOR, alpha=huang.ALPHA, gamma=huang.GAMMA,
            center_on="outer training rows", relative_tie_tolerance=huang.REL_TOL,
        ),
        methods=reporting.METHODS,
    )


def _score_selected(files: dict[str, Path], workers: int,
                    results: dict[str, ConditionResult], failures: dict[str, str]) -> None:
    if workers == 1:
        for condition, path in files.items():
            try:
                results[condition] = score_condition(condition, path)
            except Exception as exc:
                failures[condition] = f"{type(exc).__name__}: {exc}"
        return

    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(score_condition, condition, path): condition
                for condition, path in files.items()}
        for job in as_completed(jobs):
            condition = jobs[job]
            try:
                results[condition] = job.result()
            except Exception as exc:
                failures[condition] = f"{type(exc).__name__}: {exc}"


def _publish(staged: Path, output_dir: Path, *, failure_record: bool = False) -> bool:
    # Only the short publication step needs exclusive access to this output directory.
    lock = output_dir / ".light_tunnel_publish.lock"
    lock.mkdir()
    try:
        if failure_record and any((output_dir / name).is_file()
                                  for name in OUTPUT_FILES - {CONFIG_FILE}):
            return False
        files = sorted(staged.iterdir(), key=lambda path: (path.name == CONFIG_FILE, path.name))
        for source in files:
            target = output_dir / source.name
            if target.is_dir():
                raise IsADirectoryError(f"Output path is a directory: {target}")

        backup = staged / "previous"
        backup.mkdir()
        with ExitStack() as restore:
            # Moving managed files removes stale reports and lets a failed publication roll back.
            for name in sorted(OUTPUT_FILES):
                target = output_dir / name
                if target.is_file() or (target.is_symlink() and not target.is_dir()):
                    saved = target.replace(backup / name)
                    restore.callback(saved.replace, target)
            for source in files:
                written = source.replace(output_dir / source.name)
                restore.callback(written.unlink)
            restore.pop_all()
        return True
    finally:
        lock.rmdir()


def _export(
    output_dir: Path, conditions: tuple[str, ...], tables: dict[str, list[Row]],
    config: dict, details: bool,
) -> None:
    with TemporaryDirectory(dir=output_dir) as directory:
        staged = Path(directory)
        if details:
            for name, rows in tables.items():
                write_csv(staged / f"{name}.csv", rows)
            reporting.plot_gaps(staged, conditions, tables["parent_edits"])
            write_json(staged / CONFIG_FILE, config)
        else:
            compact = reporting.compact_summary(tables["summary"])
            write_csv(staged / "summary.csv", compact)
            reporting.plot_error_rates(staged, compact)
        _publish(staged, output_dir)


def _record_outcome(config: dict, status: str, results: dict[str, ConditionResult],
                    failures: dict[str, str]) -> None:
    conditions = config["conditions"]
    config.update(status=status, conditions_completed=[c for c in conditions if c in results],
                  condition_failures={c: failures[c] for c in conditions if c in failures})


def run(args: argparse.Namespace) -> int:
    conditions = tuple(condition for condition in data.CONDITIONS
                       if not args.condition or condition in args.condition)
    files = {condition: args.data_dir.resolve() / f"{condition}.csv" for condition in conditions}
    output_dir = args.output_dir.resolve()
    config = _configuration(args, files, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, ConditionResult] = {}
    failures: dict[str, str] = {}
    try:
        _score_selected(files, config["workers_effective"], results, failures)
        if failures:
            raise RuntimeError("One or more condition tasks failed.")

        audits = [results[condition].audit for condition in conditions]
        local_rows = [row for condition in conditions for row in results[condition].local_rows]
        edits = [row for condition in conditions for row in results[condition].edit_rows]
        reporting.verify_results(conditions, audits, local_rows, edits)
        metrics, summary = reporting.condition_summary(conditions, edits)
        tables = dict(data_audit=audits, local_fold_scores=local_rows, parent_edits=edits,
                      condition_metrics=metrics, summary=summary)
        _record_outcome(config, "completed", results, failures)
        _export(output_dir, conditions, tables, config, args.details)
    except (Exception, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        config["error"] = error
        for condition in conditions:
            if condition not in results:
                failures.setdefault(condition, error)
        print(error, file=sys.stderr)
        for condition in conditions:
            if condition in failures:
                print(f"{condition}: {failures[condition]}", file=sys.stderr)
        if args.details:
            _record_outcome(config, "failed", results, failures)
            try:
                with TemporaryDirectory(dir=output_dir) as directory:
                    staged = Path(directory)
                    write_json(staged / CONFIG_FILE, config)
                    if _publish(staged, output_dir, failure_record=True):
                        print(f"Run record: {output_dir / CONFIG_FILE}", file=sys.stderr)
            except OSError as record_error:
                print(f"Could not save run record: {record_error}", file=sys.stderr)
        return 1

    print(f"Scored {len(conditions)} conditions. Results: {output_dir}")
    return 0


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
