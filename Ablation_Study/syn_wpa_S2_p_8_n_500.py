"""Paired wrong-parent addition ablation on the unit sphere S^2."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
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
    verify_dag,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure


EXPERIMENT = "syn_wpa_S2_p_8_n_500"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / EXPERIMENT


@dataclass(frozen=True)
class Graph(TrueDAG):
    candidates: tuple[tuple[int, int], ...]

    def expanded(self, child: int, parent: int) -> Parents:
        return tuple(sorted((*self.parents[child], parent)))

    @property
    def local_sets(self) -> tuple[LocalSet, ...]:
        true_sets = {(child, self.parents[child]) for child, _ in self.candidates}
        additions = {(child, self.expanded(child, parent))
                     for child, parent in self.candidates}
        return tuple(sorted(true_sets | additions))


def build_graph(config: Config, simulation_id: int) -> Graph:
    graph = sample_true_dag(config, simulation_id)
    adjacency, parents = graph.adjacency, graph.parents
    reach = adjacency.astype(bool)
    for node in range(config.p):
        reach |= reach[:, node, None] & reach[None, node, :]
    candidates = []
    for child, before in enumerate(parents):
        if len(before) < config.max_indegree:
            for parent in range(config.p):
                if parent != child and parent not in before and not reach[child, parent]:
                    added = adjacency.copy()
                    added[parent, child] = 1
                    verify_dag(added, config.max_indegree)
                    candidates.append((child, parent))
    if not candidates:
        raise ValueError(f"No WPA candidates: seed {config.seed(simulation_id)}")
    return Graph(adjacency, graph.order, parents, tuple(candidates))


def score_candidates(
    config: Config, simulation_id: int, graph: Graph, components: dict[LocalSet, Components],
) -> tuple[list[Row], list[Row]]:
    if set(components) != set(graph.local_sets):
        raise ValueError("The fitted local parent sets do not match the graph.")
    candidate_rows = []
    counts: dict[str, Counter[str]] = {method: Counter() for method in METHODS}
    for candidate_id, (child, parent) in enumerate(sorted(graph.candidates), 1):
        true = components[child, graph.parents[child]]
        expanded = components[child, graph.expanded(child, parent)]
        change = Components(expanded.entropy - true.entropy,
                            expanded.mean_log_jacobian - true.mean_log_jacobian)
        for method in METHODS:
            delta = score_difference(change, 1, method, config)
            status = classify(delta, config.score_tie_tol)
            counts[method][status] += 1
            candidate_rows.append(dict(
                simulation_id=simulation_id, candidate_id=candidate_id, child=child+1,
                added_parent=parent+1, parent_count_before=len(graph.parents[child]),
                method=method, delta_entropy=change.entropy,
                delta_log_jacobian=change.mean_log_jacobian, delta_score=delta, status=status))
    errors = candidate_error_rows(config, simulation_id, len(graph.candidates), counts)
    if errors[0]["error_count"] > errors[2]["error_count"] or (
            errors[1]["error_count"] > errors[3]["error_count"]):
        raise ValueError("Positive penalty failed to reduce the strict error count.")
    return candidate_rows, errors


def graph_row(config: Config, simulation_id: int, graph: Graph) -> Row:
    empty = sum(not parents for _, parents in graph.local_sets)
    grouped = Counter(len(graph.parents[child]) for child, _ in graph.candidates)
    return dict(
        simulation_id=simulation_id, seed=config.seed(simulation_id),
        topological_order=json_text((graph.order + 1).tolist()),
        edge_count=int(graph.adjacency.sum()),
        indegree_vector=json_text(graph.adjacency.sum(axis=0).tolist()),
        candidate_count=len(graph.candidates),
        candidate_count_by_parent_count=json_text([grouped[i] for i in range(config.max_indegree)]),
        local_set_count=len(graph.local_sets), empty_local_set_count=empty,
        nonempty_local_set_count=len(graph.local_sets)-empty,
        graph_hash=sha256(graph.adjacency.tobytes(order="C")).hexdigest(),
    )


def validate_tables(tables: Tables, config: Config, simulation_id: int,
                    design: SimulationDesign[Graph]) -> None:
    graph = design.graph
    expected_graph = design.metadata
    validate_table_keys(tables, config, simulation_id, design.local_sets, design.candidate_count)
    if tables["graphs"] != [expected_graph]:
        raise ValueError(f"Graph or seed mismatch in simulation {simulation_id}.")
    by_method: dict[str, Counter[str]] = {method: Counter() for method in METHODS}
    for row in tables["candidate_scores"]:
        child, parent = graph.candidates[int(row["candidate_id"])-1]
        if (row["child"], row["added_parent"], row["parent_count_before"]) != (
                child+1, parent+1, len(graph.parents[child])):
            raise ValueError("Candidate edges do not match the graph.")
        change = Components(float(row["delta_entropy"]), float(row["delta_log_jacobian"]))
        method = str(row["method"])
        delta = score_difference(change, 1, method, config)
        if row["delta_score"] != delta or row["status"] != classify(delta, config.score_tie_tol):
            raise ValueError("Candidate scores do not match the comparison rule.")
        by_method[method][str(row["status"])] += 1
    for row in tables["simulation_errors"]:
        n = len(graph.candidates)
        counts = by_method[str(row["method"])]
        if (
            row["candidate_count"] != n or row["seed"] != expected_graph["seed"]
            or (row["error_count"], row["tie_count"], row["strict_correct_count"])
            != (counts["error"], counts["tie"], counts["correct"])
            or row["error_rate"] != counts["error"] / n or row["tie_rate"] != counts["tie"] / n
        ):
            raise ValueError("Simulation errors do not match candidate counts.")


def build_design(config: Config, simulation_id: int) -> SimulationDesign[Graph]:
    graph = build_graph(config, simulation_id)
    return SimulationDesign(graph, graph.local_sets, graph_row(config, simulation_id, graph))


def make_boxplot(config: Config, errors: list[Row], candidate_counts: list[int]) -> Figure:
    return make_error_boxplot(config, errors, candidate_counts,
                              ylabel="Wrong-parent addition error rate",
                              candidate_description="every legal single-edge addition")


def run_experiment(
    config: Config, run_dir: Path, *, start: int = 1, stop: int | None = None,
    resume: bool = False, diagnostic_plot: bool = False, workers: int = 1, details: bool = False,
) -> int:
    return run_batch(
        config, run_dir, experiment=EXPERIMENT, entry_path=Path(__file__),
        identity={}, build_design=build_design, score=score_candidates, validate=validate_tables,
        plot=make_boxplot, figure_stem="wpa_error_rate_boxplot",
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
