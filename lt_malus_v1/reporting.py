"""Paired edit comparisons, condition-level metrics, and gap panels."""

from __future__ import annotations

import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from Ablation_Study.syn_s2_common import Row, classify
from real_data_baselines import huang, kcdc

from .data import EDITS, LOCAL_KEYS, N_ROWS, OUTER_FOLDS
from .scoring import CV_LIKELIHOOD, KCDC_PARENT, REJ

FULL = "Full REJ"
ESTIMATOR = {FULL: REJ, KCDC_PARENT: KCDC_PARENT, CV_LIKELIHOOD: CV_LIKELIHOOD}
METHODS = tuple(ESTIMATOR)
GAP_LABELS = {FULL: "REJ gap (nats)", KCDC_PARENT: "Norm variance gap",
              CV_LIKELIHOOD: "Negative log-likelihood gap"}
TASKS = ("WPA", "CPD")
PENALTY = 1 / np.sqrt(N_ROWS)
REJ_TOL = 1e-8
ABSOLUTE_TOLERANCES = {FULL: REJ_TOL, KCDC_PARENT: kcdc.SCORE_TOL}
OUTCOMES = ("correct", "error", "tie", "unscorable")


def edit_scores(condition: str, local_rows: list[Row], *,
                methods: tuple[str, ...] = METHODS) -> list[Row]:
    scores = {}
    for child, parents in LOCAL_KEYS:
        parent_label = json.dumps(parents)
        for method in methods:
            estimator = ESTIMATOR[method]
            folds = [row for row in local_rows if
                     (row["child"], row["parents"], row["estimator"]) ==
                     (child, parent_label, estimator)]
            if sorted(row["outer_fold"] for row in folds) != list(range(OUTER_FOLDS)):
                raise ValueError(f"Incomplete or duplicate folds for {condition}, {child}, {parents}, {method}")
            failures = [f'fold {row["outer_fold"]}: {row["reason"]}'
                        for row in folds if row["status"] != "ok"]
            if failures:
                scores[child, parents, estimator] = None, " | ".join(failures)
            else:
                weights = [row["n_held_out"] for row in folds] if estimator == REJ else None
                mean = float(np.average([row["score"] for row in folds], weights=weights))
                scores[child, parents, estimator] = mean, None

    rows = []
    for edit in EDITS:
        for method in methods:
            estimator = ESTIMATOR[method]
            reference, reference_reason = scores[edit.child, edit.reference, estimator]
            edited, edited_reason = scores[edit.child, edit.edited, estimator]
            if method == FULL:
                if reference is not None:
                    reference += len(edit.reference) * PENALTY
                if edited is not None:
                    edited += len(edit.edited) * PENALTY

            delta = None
            tolerance = ABSOLUTE_TOLERANCES.get(method)
            outcome = "unscorable"
            if reference is not None and edited is not None:
                delta = float(edited - reference)
                if method == CV_LIKELIHOOD:
                    tolerance = huang.tolerance(reference, edited)
                outcome = classify(delta, tolerance)

            reasons = [f"{label}: {reason}" for label, reason in
                       (("reference", reference_reason), ("edited", edited_reason)) if reason]
            rows.append(dict(
                condition=condition, edit_id=edit.id, method=method, task=edit.task,
                child=edit.child, reference_parents=json.dumps(edit.reference),
                edited_parents=json.dumps(edit.edited), reference_score=reference,
                edited_score=edited, delta=delta, tolerance=tolerance, outcome=outcome,
                reason=" | ".join(reasons) or None,
            ))
    return rows


def _verify_keys(rows: list[Row], columns: tuple[str, ...], expected: set[tuple]) -> None:
    keys = {tuple(row[column] for column in columns) for row in rows}
    if len(keys) != len(rows) or keys != expected:
        raise ValueError(f"Incomplete or duplicate keys for {columns}")


def verify_results(conditions: tuple[str, ...], audits: list[Row],
                   local_rows: list[Row], edits: list[Row], *,
                   methods: tuple[str, ...] = METHODS) -> None:
    estimators = tuple(ESTIMATOR[method] for method in methods)
    _verify_keys(audits, ("condition",), {(condition,) for condition in conditions})
    _verify_keys(local_rows, ("condition", "child", "parents", "outer_fold", "estimator"), {
        (condition, child, json.dumps(parents), fold, estimator)
        for condition, (child, parents), fold, estimator in
        product(conditions, LOCAL_KEYS, range(OUTER_FOLDS), estimators)
    })
    _verify_keys(edits, ("condition", "edit_id", "method"),
                 set(product(conditions, (edit.id for edit in EDITS), methods)))


def _metrics(outcomes: list[str]) -> Row:
    counts = Counter(outcomes)
    n = len(outcomes)
    scorable = n - counts["unscorable"]
    return dict(
        n=n, **{outcome: counts[outcome] for outcome in OUTCOMES},
        error_rate=counts["error"] / n, correct_rate=counts["correct"] / n,
        coverage=scorable / n, tie_rate=counts["tie"] / n,
        unscorable_rate=counts["unscorable"] / n,
        scorable_error_rate=counts["error"] / scorable if scorable else None,
    )


def _summary_fields() -> Row:
    return dict(
        record_type=None, task=None, method=None, compared_to=None, conditions=None,
        n=None, correct=None, error=None, tie=None, unscorable=None, coverage=None,
        mean_correct_rate=None, mean_error_rate=None, min_error_rate=None, max_error_rate=None,
        mean_coverage=None, min_coverage=None, max_coverage=None,
        mean_paired_error_rate_difference=None, min_paired_error_rate_difference=None,
        max_paired_error_rate_difference=None,
    )


def condition_summary(conditions: tuple[str, ...], edits: list[Row]) -> tuple[list[Row], list[Row]]:
    outcomes = {(row["condition"], row["edit_id"], row["method"]): row["outcome"]
                for row in edits}
    groups = {
        task: tuple(edit.id for edit in EDITS if edit.task == task) for task in TASKS
    }
    groups.update(
        CPD_angle=tuple(edit.id for edit in EDITS if edit.task == "CPD" and edit.child != "V"),
        CPD_light=tuple(edit.id for edit in EDITS if edit.task == "CPD" and edit.child == "V"),
    )
    metrics = {
        (condition, method, task): _metrics([outcomes[condition, edit_id, method]
                                             for edit_id in edit_ids])
        for condition, method in product(conditions, METHODS) for task, edit_ids in groups.items()
    }
    condition_rows = [
        dict(condition=condition, method=method, task=task, **metrics[condition, method, task])
        for condition, method, task in product(conditions, METHODS, TASKS)
    ]

    summary = []
    fields = _summary_fields()
    for method, task in product(METHODS, groups):
        per_condition = [metrics[condition, method, task] for condition in conditions]
        counts = {key: sum(row[key] for row in per_condition) for key in ("n", *OUTCOMES)}
        error_rates = [row["error_rate"] for row in per_condition]
        coverages = [row["coverage"] for row in per_condition]
        summary.append(dict(
            fields, record_type="method", task=task, method=method, conditions=len(conditions),
            **counts, coverage=1 - counts["unscorable"] / counts["n"],
            mean_correct_rate=float(np.mean([row["correct_rate"] for row in per_condition])),
            mean_error_rate=float(np.mean(error_rates)), min_error_rate=min(error_rates),
            max_error_rate=max(error_rates), mean_coverage=float(np.mean(coverages)),
            min_coverage=min(coverages), max_coverage=max(coverages),
        ))
    for compared_to, task in product(METHODS[1:], TASKS):
        edit_ids = groups[task]
        differences = [
            sum(int(outcomes[condition, edit_id, FULL] == "error") -
                int(outcomes[condition, edit_id, compared_to] == "error")
                for edit_id in edit_ids) / len(edit_ids)
            for condition in conditions
        ]
        summary.append(dict(
            fields, record_type="paired_error_rate_difference", task=task, method=FULL,
            compared_to=compared_to, conditions=len(conditions), n=len(conditions) * len(edit_ids),
            mean_paired_error_rate_difference=float(np.mean(differences)),
            min_paired_error_rate_difference=min(differences),
            max_paired_error_rate_difference=max(differences),
        ))
    return condition_rows, summary


def plot_gaps(path: Path, conditions: tuple[str, ...], edits: list[Row]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    keyed = {(row["condition"], row["edit_id"], row["method"]): row for row in edits}
    panels = {
        method: [[keyed[condition, edit.id, method] for edit in EDITS] for condition in conditions]
        for method in METHODS
    }

    height = max(3.1, 2.1 + 0.32 * len(conditions))
    fig, axes = plt.subplots(1, len(METHODS), figsize=(5.8 * len(METHODS), height), layout="constrained")
    cmap = plt.get_cmap("RdBu").with_extremes(bad="#d9d9d9")
    try:
        for method, axis in zip(METHODS, axes):
            panel = panels[method]
            values = np.array([[row["delta"] for row in line] for line in panel], dtype=float)
            scale = max((abs(row["delta"]) for line in panel for row in line
                         if row["delta"] is not None), default=0.) or 1.
            x_edges = np.arange(len(EDITS) + 1) - 0.5
            y_edges = np.arange(len(conditions) + 1) - 0.5
            image = axis.pcolormesh(x_edges, y_edges, values, cmap=cmap, vmin=-scale, vmax=scale)
            bar = fig.colorbar(image, ax=axis, label=GAP_LABELS[method], shrink=.84)
            bar.solids.set_rasterized(False)
            axis.invert_yaxis()
            axis.set_title(method)
            axis.set_xticks(range(len(EDITS)), [edit.label for edit in EDITS],
                            rotation=35, ha="right", fontsize=9)
            axis.set_yticks(range(len(conditions)), [label.replace("_", " ") for label in conditions],
                            fontsize=9)
            for y, line in enumerate(panel):
                for x, row in enumerate(line):
                    if row["outcome"] in ("correct", "error"):
                        # Small, nonzero gaps can be nearly white on a shared linear scale.
                        gap = float(row["delta"])
                        color = "white" if abs(gap) > .6 * scale else "#152632"
                        axis.text(x, y, f"{gap:+.2g}", ha="center", va="center", color=color, fontsize=7)
                    elif row["outcome"] == "tie":
                        axis.scatter(x, y, marker="o", facecolors="none", edgecolors="black", s=40)
                    elif row["outcome"] == "unscorable":
                        axis.scatter(x, y, marker="x", color="black", s=40)
        fig.supxlabel(
            "Edited minus reference. Δ > τ favors the reference. "
            f"○ tie (τ = 10⁻⁸ for REJ, 10⁻¹² for KCDC, 10⁻¹⁰ max(1, |scores|) for {CV_LIKELIHOOD}).   × unscorable.",
            fontsize=9,
        )
        fig.savefig(path / "edit_gaps.pdf")
    finally:
        plt.close(fig)


def compact_summary(summary: list[Row]) -> list[Row]:
    """Keep all four decision counts visible alongside strict error rates."""
    columns = ("task", "method", "conditions", "n", "error", "mean_error_rate",
               "correct", "tie", "unscorable", "mean_correct_rate", "mean_coverage")
    return [{column: row[column] for column in columns}
            for row in summary if row["record_type"] == "method"]


def plot_error_rates(path: Path, summary: list[Row]) -> None:
    """Plot the mean error rates from the compact summary."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    by_key = {(row["task"], row["method"]): row for row in summary}
    show_counts = any(row["tie"] or row["unscorable"] for row in summary)
    panels = (
        ("Overall", (("WPA", "WPA", "#32618D"), ("CPD", "CPD", "#82572F"))),
        ("CPD by response", (("CPD_angle", "Mechanical angle", "#176852"),
                             ("CPD_light", "Light intensity", "#74558E"))),
    )
    positions = np.arange(len(METHODS))
    width = .34
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(14, 5.3), layout="constrained")
    try:
        for axis, (title, series) in zip(axes, panels):
            for offset, (task, label, color) in zip((-width / 2, width / 2), series):
                rows = [by_key[task, method] for method in METHODS]
                values = [float(row["mean_error_rate"]) for row in rows]
                bars = axis.bar(positions + offset, values, width=width, label=label, color=color)
                labels = [
                    f"{100 * value:.2f}".rstrip("0").rstrip(".") + "%"
                    + (f"\n{row['tie']} / {row['unscorable']}" if show_counts else "")
                    for value, row in zip(values, rows)
                ]
                axis.bar_label(bars, labels=labels, padding=4, fontsize=9)
            axis.set_title(title)
            axis.set_xticks(positions, [method.replace(" (", "\n(") for method in METHODS])
            axis.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncols=2, frameon=False)
            axis.set_axisbelow(True)
            axis.grid(axis="y", alpha=.22)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Mean error rate across conditions")
        maximum = max(float(row["mean_error_rate"]) for row in summary)
        upper = max(.1, np.ceil(maximum * 10) / 10)
        axes[0].set_yticks(np.linspace(0., upper, 6))
        axes[0].set_ylim(0., 1.2 * upper)
        axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1.))
        count_note = ("Labels below each percentage show ties / unscorable cases." if show_counts
                      else "All methods had 0 ties and 0 unscorable cases.")
        figure.supxlabel(
            f"{count_note}\n"
            "For mechanical-angle deletions, the KCDC adaptation assigns zero variance to the empty set "
            "and cannot strictly favor the reference.",
            fontsize=9,
        )
        figure.savefig(path / "error_rate.pdf")
    finally:
        plt.close(figure)
