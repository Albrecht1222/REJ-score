"""Paired correct-parent deletion ablation on the unit sphere S^2."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from .syn_s2_common import (
    METHODS,
    PROJECT_ROOT,
    Components,
    Config,
    LocalSet,
    Parents,
    Row,
    SimulationDesign,
    Tables,
    TrueDAG,
    candidate_error_rows,
    classify,
    json_text,
    make_boxplot as make_error_boxplot,
    parse_run_args,
    run_batch,
    sample_true_dag,
    score_difference,
    validate_table_keys,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

EXPERIMENT = "syn_cpd_S2_p_8_n_500"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXPERIMENT
EDGE_COUNT_CHANGE = -1
Candidates = tuple[tuple[int, int], ...]


def build_deletion_candidates(graph: TrueDAG) -> Candidates:
    candidates = tuple((child, parent) for child, parents in enumerate(graph.parents)
                       for parent in sorted(parents))
    if not candidates:
        raise ValueError("The true graph has no edge to delete.")
    return candidates


def reduced_parents(graph: TrueDAG, child: int, parent: int) -> Parents:
    before = graph.parents[child]
    if parent not in before:
        raise ValueError(f"Cannot delete {parent + 1} → {child + 1}: not a true edge.")
    return tuple(p for p in before if p != parent)


def collect_cpd_local_sets(graph: TrueDAG, candidates: Candidates) -> tuple[LocalSet, ...]:
    true_sets = {(child, parents) for child, parents in enumerate(graph.parents) if parents}
    reduced_sets = {(child, reduced_parents(graph, child, parent)) for child, parent in candidates}
    return tuple(sorted(true_sets | reduced_sets))


def graph_row(config: Config, simulation_id: int, graph: TrueDAG,
              candidates: Candidates, local_sets: tuple[LocalSet, ...]) -> Row:
    empty = sum(not parents for _, parents in local_sets)
    grouped = Counter(len(graph.parents[child]) for child, _ in candidates)
    return dict(
        simulation_id=simulation_id, seed=config.seed(simulation_id),
        topological_order=json_text((graph.order + 1).tolist()),
        edge_count=int(graph.adjacency.sum()),
        indegree_vector=json_text([len(parents) for parents in graph.parents]),
        true_parents=json_text([[p + 1 for p in parents] for parents in graph.parents]),
        candidate_count=len(candidates),
        candidate_count_by_parent_count=json_text([
            grouped[degree] for degree in range(1, config.max_indegree + 1)
        ]),
        local_set_count=len(local_sets), empty_local_set_count=empty,
        nonempty_local_set_count=len(local_sets) - empty,
        graph_hash=sha256(graph.adjacency.tobytes(order="C")).hexdigest(),
    )


def build_design(config: Config, simulation_id: int) -> SimulationDesign[TrueDAG]:
    graph = sample_true_dag(config, simulation_id)
    candidates = build_deletion_candidates(graph)
    local_sets = collect_cpd_local_sets(graph, candidates)
    return SimulationDesign(graph, local_sets,
                            graph_row(config, simulation_id, graph, candidates, local_sets))


def score_deletion_candidates(
    config: Config, simulation_id: int, graph: TrueDAG, components: dict[LocalSet, Components],
) -> tuple[list[Row], list[Row]]:
    candidates = build_deletion_candidates(graph)
    if set(components) != set(collect_cpd_local_sets(graph, candidates)):
        raise ValueError("The fitted local parent sets do not match the deletion design.")

    candidate_rows = []
    counts: dict[str, Counter[str]] = {method: Counter() for method in METHODS}
    for candidate_id, (child, parent) in enumerate(candidates, 1):
        before, after = graph.parents[child], reduced_parents(graph, child, parent)
        true, reduced = components[child, before], components[child, after]
        change = Components(reduced.entropy - true.entropy,
                            reduced.mean_log_jacobian - true.mean_log_jacobian)
        deltas = [score_difference(change, EDGE_COUNT_CHANGE, method, config) for method in METHODS]
        for penalized, unpenalized in zip(deltas[:2], deltas[2:], strict=True):
            if penalized != unpenalized - config.penalty:
                raise ValueError("The deletion score did not shift by the single-edge penalty.")
        edge = dict(
            simulation_id=simulation_id, candidate_id=candidate_id, child=child + 1,
            removed_parent=parent + 1, parents_before=json_text([p + 1 for p in before]),
            parents_after=json_text([p + 1 for p in after]),
            parent_count_before=len(before), parent_count_after=len(after),
        )
        for method, delta in zip(METHODS, deltas, strict=True):
            status = classify(delta, config.score_tie_tol)
            counts[method][status] += 1
            candidate_rows.append(dict(
                **edge, method=method, delta_entropy=change.entropy,
                delta_log_jacobian=change.mean_log_jacobian, delta_score=delta, status=status,
            ))

    errors = candidate_error_rows(config, simulation_id, len(candidates), counts)
    for penalized, unpenalized in zip(errors[:2], errors[2:], strict=True):
        if penalized["error_count"] < unpenalized["error_count"]:
            raise ValueError("The deletion penalty decreased the strict error count.")
    return candidate_rows, errors


def validate_tables(tables: Tables, config: Config, simulation_id: int,
                    design: SimulationDesign[TrueDAG]) -> None:
    validate_table_keys(tables, config, simulation_id, design.local_sets, design.candidate_count)
    if tables["graphs"] != [design.metadata]:
        raise ValueError(f"Graph or seed mismatch in simulation {simulation_id}.")
    components = {
        (int(row["node"]) - 1, tuple(parent - 1 for parent in json.loads(str(row["parents"])))):
        Components(float(row["entropy"]), float(row["mean_log_jacobian"]))
        for row in tables["local_scores"]
    }
    expected_scores, expected_errors = score_deletion_candidates(
        config, simulation_id, design.graph, components)
    if tables["candidate_scores"] != expected_scores:
        raise ValueError("Saved deletion comparisons do not match the graph and local scores.")
    if tables["simulation_errors"] != expected_errors:
        raise ValueError("Simulation errors do not match deletion candidate counts.")


def make_boxplot(config: Config, errors: list[Row], candidate_counts: list[int]) -> Figure:
    return make_error_boxplot(
        config, errors, candidate_counts, ylabel="True-parent deletion error rate",
        candidate_description="every single deletion of a true edge",
        interpretation="\nAn error occurs when the score strictly favors deleting the edge.",
    )


def run_experiment(
    config: Config, run_dir: Path, *, start: int = 1, stop: int | None = None,
    resume: bool = False, diagnostic_plot: bool = False, workers: int = 1, details: bool = False,
) -> int:
    return run_batch(
        config, run_dir, experiment=EXPERIMENT, entry_path=Path(__file__),
        identity={"experiment": "CPD", "candidate_operation": "delete"},
        build_design=build_design, score=score_deletion_candidates, validate=validate_tables,
        plot=make_boxplot, figure_stem="cpd_error_rate_boxplot",
        start=start, stop=stop, resume=resume, diagnostic_plot=diagnostic_plot,
        workers=workers, details=details,
    )


def main() -> int:
    args = parse_run_args(__doc__)
    run_experiment(Config(device=args.device), OUTPUT_ROOT / args.run_id,
                   start=args.start, stop=args.stop,
                   resume=args.resume, diagnostic_plot=args.diagnostic_plot,
                   workers=args.workers, details=args.details)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
