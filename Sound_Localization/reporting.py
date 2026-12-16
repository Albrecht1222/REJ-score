"""Build auditable listener summaries, matched comparisons, and figures."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from Ablation_Study.syn_s2_common import Row, json_text

from . import scoring
from .data import GROUPS, SEED, Dataset, IntArray, Listener
from .scoring import DIRECTIONS, FULL_REJ, KCDC, METHODS, NO_JACOBIAN

BOOTSTRAP_REPS = 10_000
CI_QUANTILES = (.025, .975)
COLORS = ("#176852", "#9A4038", "#B68832", "#CED4DB")


def input_audit(dataset: Dataset) -> list[Row]:
    fit_paths = {pair.fit.path for pair in dataset.pairs}
    score_paths = {pair.score.path for pair in dataset.pairs}
    rows = []
    for record in dataset.files:
        fold = dataset.inner_folds.get(record.listener) if record.phase == "primary" else None
        reason = None
        if record.phase == "primary":
            role = "development" if fold is not None else "holdout"
            reason = "HRTF 9 excluded from analysis"
        elif record.path in dataset.incomplete_paths:
            role = "excluded"
            reason = "incomplete listener-day"
        else:
            roles = ["fit"] if record.path in fit_paths else []
            if record.path in score_paths:
                roles.append("score")
            role = "+".join(roles)
        rows.append(dict(
            path=record.path, sha256=record.sha256, group=record.group, listener_id=record.listener_id,
            timestamp=record.timestamp.isoformat(), total_rows=record.total_rows,
            hrtf_counts=json_text(dict(record.hrtf_counts)), analysis_rows=len(record.x),
            phase=record.phase, role=role, reason=reason,
            inner_fold=None if fold is None else fold + 1,
        ))
    return rows


def block_pair_rows(dataset: Dataset) -> list[Row]:
    return [
        dict(pair_id=pair.pair_id, group=pair.fit.group, listener_id=pair.fit.listener_id,
             date=pair.fit.timestamp.date().isoformat(), training_file=pair.fit.path,
             scoring_file=pair.score.path, training_rows=len(pair.fit.x), scoring_rows=len(pair.score.x))
        for pair in dataset.pairs
    ]


def _counts(rows: list[Row]) -> dict[str, int]:
    observed = Counter(row["direction"] for row in rows)
    return {direction: observed[direction] for direction in DIRECTIONS}


def _listener_key(row: Row) -> Listener:
    return str(row["group"]), str(row["listener_id"])


def _strict_indicators(rows: list[Row]) -> IntArray:
    return np.array([row["strict_correct"] for row in rows], dtype=np.intp)


def bootstrap_indices(listeners: list[Listener]) -> IntArray:
    """Positions in the observed sample, drawn in group and directory order."""
    by_group = [[i for i, listener in enumerate(listeners) if listener[0] == group]
                for group in GROUPS]
    groups = [sorted(positions, key=lambda i: listeners[i][1]) for positions in by_group if positions]
    counts = np.array([len(group) for group in groups], dtype=np.intp)
    offsets = np.repeat(np.cumsum(counts) - counts, counts)
    bounds = np.repeat(counts, counts)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(bounds, size=(BOOTSTRAP_REPS, len(listeners)))
    return np.concatenate(groups)[draws + offsets]


def _interval(values: IntArray, indices: IntArray | None) -> tuple[float | None, float | None]:
    if indices is None:
        return None, None
    low, high = np.quantile(values[indices].mean(axis=1), CI_QUANTILES, method="linear")
    return float(low), float(high)


def _block_listener_rows(rows: list[Row]) -> list[Row]:
    report = []
    by_listener: dict[Listener, list[Row]] = defaultdict(list)
    for row in rows:
        by_listener[_listener_key(row)].append(row)
    for (group, listener), matches in sorted(by_listener.items()):
        counts = _counts(matches)
        n = len(matches)
        report.append(dict(
            group=group, listener_id=listener, method=rows[0]["method"], k=rows[0]["k"],
            block_pairs=n, **counts, strict_forward_rate=counts["forward"] / n,
            coverage_rate=(n - counts["unscorable"]) / n,
        ))
    return report


def _summary_row(
    rows: list[Row], block_rows: list[Row], indices: IntArray | None,
) -> Row:
    first = rows[0]
    n = len(rows)
    counts = _counts(rows)
    rate = counts["forward"] / n
    if block_rows:
        rate = float(np.mean([row["strict_forward_rate"] for row in block_rows]))
    low, high = _interval(_strict_indicators(rows), indices)
    valid = [row["delta"] for row in rows if row["delta"] is not None]
    q1, median, q3 = map(float, np.quantile(valid, [.25, .5, .75])) if valid else (None,) * 3
    return dict(
        phase=first["phase"], method=first["method"], k=first["k"], score_units=first["score_units"],
        denominator=n, listeners=len(block_rows) if block_rows else n,
        rate_weighting="listener_macro" if block_rows else "listener",
        **counts, strict_correct_rate=rate, coverage_rate=(n - counts["unscorable"]) / n,
        strict_correct_ci_low=low, strict_correct_ci_high=high,
        delta_q1=q1, delta_median=median, delta_q3=q3,
    )


def _paired_rows(
    rows: list[Row], baseline: list[Row], indices: IntArray | None,
) -> Row:
    if [row["unit_id"] for row in rows] != [row["unit_id"] for row in baseline]:
        raise ValueError("Matched comparison requires the same scoring units in the same order")
    forward = _strict_indicators(rows)
    comparator_forward = _strict_indicators(baseline)
    contrasts = forward - comparator_forward
    first = rows[0]
    is_primary = first["phase"] == "primary"
    listeners: dict[Listener, list[int]] = defaultdict(list)
    for row, delta in zip(rows, contrasts):
        listeners[_listener_key(row)].append(int(delta))
    contrast = float(np.mean([np.mean(values) for values in listeners.values()]))
    low, high = _interval(contrasts, indices)
    categories = Counter((a["direction"], b["direction"]) for a, b in zip(rows, baseline))
    cross_table = {f"n_{a}_{b}": categories[a, b] if is_primary else None
                   for a, b in product(DIRECTIONS, repeat=2)}
    return dict(
        phase=first["phase"], method=first["method"], k=first["k"],
        comparator=baseline[0]["method"], comparator_k=baseline[0]["k"],
        forward=int(forward.sum()), comparator_forward=int(comparator_forward.sum()),
        denominator=len(rows), listeners=len(listeners),
        rate_weighting="listener" if is_primary else "listener_macro",
        strict_correct_rate_difference=contrast, ci_low=low, ci_high=high, **cross_table,
    )


def summarize(scores: list[Row], diagnostic_run: bool) -> tuple[list[Row], list[Row], list[Row]]:
    by_method: dict[tuple[str, str, int | None], list[Row]] = defaultdict(list)
    for row in scores:
        by_method[str(row["phase"]), str(row["method"]), row["k"]].append(row)
    summary = []
    by_listener = []
    paired = []
    for phase, phase_k in (("primary", scoring.PRIMARY_K), ("blocks", scoring.BLOCK_K)):
        if (phase, FULL_REJ, phase_k) not in by_method:
            continue
        full = by_method[phase, FULL_REJ, phase_k]
        indices = None
        if phase == "primary" and not diagnostic_run:
            indices = bootstrap_indices([_listener_key(row) for row in full])
        for method in METHODS:
            k = None if method == KCDC else phase_k
            rows = by_method[phase, method, k]
            block_rows = _block_listener_rows(rows) if phase == "blocks" else []
            by_listener.extend(block_rows)
            summary.append(_summary_row(rows, block_rows, indices))
        for method, k in ((NO_JACOBIAN, phase_k), (KCDC, None)):
            paired.append(_paired_rows(full, by_method[phase, method, k], indices))
    return summary, by_listener, paired


def error_summary(summary: list[Row]) -> list[Row]:
    return [
        dict(phase=row["phase"], method=row["method"], k=row["k"],
             denominator=row["denominator"], listeners=row["listeners"],
             error_count=row["denominator"] - row["forward"],
             error_rate=1.0 - row["strict_correct_rate"])
        for row in summary
    ]


def _new_figure(size: tuple[float, float]) -> Figure:
    figure = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def plot_primary(scores: list[Row], output: Path) -> None:
    rows = {method: [row for row in scores if row["phase"] == "primary"
                     and row["method"] == method and row["k"] in (None, scoring.PRIMARY_K)]
            for method in METHODS}
    if not rows[FULL_REJ]:
        return
    figure = _new_figure((10., max(4., .27 * len(rows[FULL_REJ]) + 2.)))
    figure.suptitle("Direction score gaps by listener")
    rej_axis, kcdc_axis = figure.subplots(1, 2, sharey=True)
    labels = [f"{row['group']} / {row['listener_id']}" for row in rows[FULL_REJ]]
    for index, (full, ablation) in enumerate(zip(rows[FULL_REJ], rows[NO_JACOBIAN])):
        if full["delta"] is not None and ablation["delta"] is not None:
            rej_axis.plot([full["delta"], ablation["delta"]], [index, index],
                          color="#A7ADB4", zorder=1)
    for method, axis, marker, color in (
        (FULL_REJ, rej_axis, "o", "#176852"),
        (NO_JACOBIAN, rej_axis, "s", "#82572F"),
        (KCDC, kcdc_axis, "o", "#32618D"),
    ):
        valid = [(i, row["delta"]) for i, row in enumerate(rows[method]) if row["delta"] is not None]
        axis.scatter([delta for _, delta in valid], [i for i, _ in valid], marker=marker,
                     facecolors="none", edgecolors=color, zorder=2,
                     label=f"{method} ({len(labels) - len(valid)} unscorable)")
    for axis in (rej_axis, kcdc_axis):
        axis.axvline(0., color="#555555", linestyle="--", linewidth=.9, zorder=0)
        axis.legend(loc="lower center", bbox_to_anchor=(.5, 1.), fontsize=8, frameon=False)
        axis.set_ylim(len(labels) - .4, -.6)
    rej_axis.set_yticks(np.arange(len(labels)), labels)
    rej_axis.set_xlabel(f"REJ score gap (nats, k={scoring.PRIMARY_K})")
    kcdc_axis.set_xlabel("KCDC embedding norm variance gap")
    figure.savefig(output / "primary_direction.pdf")


def plot_blocks(by_listener: list[Row], output: Path) -> None:
    if not by_listener:
        return
    figure = _new_figure((11., 4.8))
    axes = figure.subplots(1, 3, sharey=True, sharex=True)
    for axis, method in zip(axes, METHODS):
        rows = [row for row in by_listener if row["method"] == method]
        labels = [f"{row['listener_id']} (n={row['block_pairs']})" for row in rows]
        positions = np.arange(len(rows))
        left = np.zeros(len(rows))
        for direction, color in zip(DIRECTIONS, COLORS):
            values = np.array([int(row[direction]) / int(row["block_pairs"]) for row in rows])
            axis.barh(positions, values, left=left, color=color, label=direction)
            left += values
        failures = sum(int(row["unscorable"]) for row in rows)
        axis.set_title(f"{method}\n{failures} unscorable")
        axis.set_xlabel("Fraction of block pairs")
    axes[0].set_yticks(positions, labels)
    axes[0].set_ylim(len(labels) - .4, -.6)
    axes[0].set_xlim(0., 1.)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4)
    figure.savefig(output / "block_direction.pdf")


def plot_error_rates(errors: list[Row], output: Path) -> None:
    for phase, name, title, ylabel in (
        ("primary", "primary_error_rate.pdf", "Primary experiment", "Listener error rate"),
        ("blocks", "block_error_rate.pdf", "Training blocks", "Listener-averaged error rate"),
    ):
        rows = {row["method"]: row for row in errors if row["phase"] == phase}
        if not rows:
            continue
        rates = [rows[method]["error_rate"] for method in METHODS]
        figure = _new_figure((6.4, 4.2))
        axis = figure.subplots()
        bars = axis.bar(METHODS, rates, width=.58, color=["#176852", "#82572F", "#32618D"])
        axis.bar_label(bars, labels=[f"{rate:.2%}" for rate in rates], padding=4)
        axis.set_title(f"{title} (REJ k={rows[FULL_REJ]['k']})")
        axis.set_ylabel(ylabel)
        axis.set_ylim(0., 1.12)
        axis.set_yticks(np.linspace(0., 1., 6))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
        figure.savefig(output / name)
