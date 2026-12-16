"""Score the two directed graphs on one held-out listener or block."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from Ablation_Study.syn_s2_common import Config, Row, knn_entropy, log_jacobian

from .data import FloatArray, TrialFile
from .geometry import BASE, CUT_MARGIN, RESIDUAL_NORM_TOL, MeanResult, distance, transported_residuals
from .models import KCDCModel, KernelFit, NODES, TrainingSample, diagnostic

FULL_REJ, NO_JACOBIAN, KCDC = METHODS = ("Full REJ", "No Jacobian", "KCDC")
DIRECTIONS = ("forward", "reverse", "tie", "unscorable")
REJ_TOL = 1e-8
KCDC_TOL = 1e-12
PRIMARY_K = 2
BLOCK_K = 32
JACOBIAN_SMALL_ANGLE = 1e-4
GEOMETRY_CONFIG = Config(cut_locus_margin=CUT_MARGIN, jacobian_small_angle=JACOBIAN_SMALL_ANGLE)


def classification(delta: float | None, tolerance: float) -> str:
    if delta is None or not np.isfinite(delta):
        return "unscorable"
    if delta > tolerance:
        return "forward"
    if delta < -tolerance:
        return "reverse"
    return "tie"


def unit_fields(record: TrialFile, unit_id: str, sample: TrainingSample) -> Row:
    return dict(
        phase=record.phase, unit_id=unit_id, group=record.group, listener_id=record.listener_id,
        pair_id=unit_id if record.phase == "blocks" else None,
        training_source=sample.source, scoring_file=record.path,
        training_rows=len(sample.x), scoring_rows=len(record.x),
    )


def residuals(
    predictions: FloatArray, observations: FloatArray,
) -> tuple[FloatArray | None, FloatArray, list[tuple[int, str]]]:
    radii = distance(predictions, observations)
    failures = [
        (int(index), reason)
        for offending, reason in (
            (radii >= np.pi - CUT_MARGIN, "observation at prediction cut locus"),
            (distance(predictions, BASE) >= np.pi - CUT_MARGIN, "reference at prediction cut locus"),
        )
        for index in np.flatnonzero(offending)
    ]
    if failures:
        return None, radii, failures
    residual = transported_residuals(predictions, observations, radii)
    invalid = ~np.isfinite(residual).all(axis=1) | ~np.isclose(
        np.linalg.norm(residual, axis=1), radii, atol=RESIDUAL_NORM_TOL, rtol=0.,
    )
    failures = [(int(index), "invalid transported residual norm") for index in np.flatnonzero(invalid)]
    return residual if not failures else None, radii, failures


def _local_components(
    fields: Row, record: TrialFile, sample: TrainingSample, node: str,
    model: MeanResult | KernelFit, inputs: FloatArray, observations: FloatArray,
    k_values: tuple[int, ...], diagnostics: list[Row],
) -> list[Row]:
    unit_id = str(fields["unit_id"])
    residual = None
    jacobian = None
    max_radius = None
    failure = model.failure
    if failure is not None:
        diagnostics.append(diagnostic(sample, node, "prediction_failure", unit_id=unit_id,
                                      path=record.path, reason=failure))
    else:
        results = model.predict(inputs) if isinstance(model, KernelFit) else [model] * len(inputs)
        gradients = [row.gradient_norm for row in results if row.gradient_norm is not None]
        diagnostics.append(diagnostic(
            sample, node, "prediction_batch", unit_id=unit_id, path=record.path,
            max_gradient=max(gradients, default=None),
        ))
        bad_queries = [(index, result.failure) for index, result in enumerate(results)
                       if result.failure is not None]
        if bad_queries:
            failure = "; ".join(dict.fromkeys(reason for _, reason in bad_queries))
            for index, reason in bad_queries:
                diagnostics.append(diagnostic(
                    sample, node, "prediction_failure", unit_id=unit_id, path=record.path,
                    line=int(record.lines[index]), reason=reason,
                    max_gradient=results[index].gradient_norm,
                ))
        else:
            predictions = np.stack([row.point for row in results])
            residual, radii, invalid = residuals(predictions, observations)
            max_radius = float(radii.max())
            if invalid:
                failure = "; ".join(dict.fromkeys(reason for _, reason in invalid))
                for index, reason in invalid:
                    diagnostics.append(diagnostic(
                        sample, node, "residual_failure", unit_id=unit_id, path=record.path,
                        line=int(record.lines[index]), reason=reason,
                    ))
            else:
                jacobian = float(log_jacobian(radii, GEOMETRY_CONFIG).mean())

    minimum_radii = {}
    if residual is not None:
        # Retain zero radii for diagnostics, even when the shared estimator
        # rejects the corresponding entropy. Use one query across all k.
        valid_k = [k for k in k_values if 1 <= k < len(residual)]
        if valid_k:
            radii = cKDTree(residual).query(residual, k=[k + 1 for k in valid_k])[0]
            minimum_radii = dict(zip(valid_k, map(float, radii.min(axis=0))))

    rows = []
    for k in k_values:
        entropy = None
        entropy_failure = failure
        if residual is not None:
            try:
                entropy = knn_entropy(residual, k)
            except ValueError as error:
                entropy_failure = str(error)
        rows.append(dict(
            **fields, node=node, k=k, entropy=entropy, mean_log_jacobian=jacobian,
            min_knn_radius=minimum_radii.get(k), max_residual_angle=max_radius,
            status="ok" if entropy_failure is None else "unscorable",
            failure_reason=entropy_failure,
        ))
    return rows


def direction_row(
    fields: Row, method: str, k: int | None,
    forward: float | None, reverse: float | None, reasons: list[str],
) -> Row:
    delta = reverse - forward if forward is not None and reverse is not None else None
    direction = classification(delta, KCDC_TOL if method == KCDC else REJ_TOL)
    return dict(
        **fields, method=method, k=k,
        score_units="embedding norm variance" if method == KCDC else "nats",
        score_forward=forward, score_reverse=reverse, delta=delta, direction=direction,
        strict_correct=int(direction == "forward"), failure_reason="; ".join(dict.fromkeys(reasons)) or None,
    )


def _rej_directions(fields: Row, locals_at_k: list[Row], k: int) -> list[Row]:
    rows = []
    reasons = [f"{row['node']}: {row['failure_reason']}" for row in locals_at_k if row["failure_reason"]]
    for method in (FULL_REJ, NO_JACOBIAN):
        local_scores = []
        for row in locals_at_k:
            h = row["entropy"]
            j = row["mean_log_jacobian"]
            value = None
            if h is not None:
                value = float(h) if method == NO_JACOBIAN else float(h) - float(j)
            local_scores.append(value)
        a, b, c, d = local_scores
        forward = a + b if a is not None and b is not None else None
        reverse = c + d if c is not None and d is not None else None
        rows.append(direction_row(fields, method, k, forward, reverse, reasons))
    return rows


def _kcdc_direction(
    fields: Row, record: TrialFile, sample: TrainingSample,
    models: tuple[KCDCModel | str, KCDCModel | str], diagnostics: list[Row],
) -> Row:
    scores = []
    reasons = []
    for model, inputs, node in zip(models, (record.x, record.y), (NODES[1], NODES[3])):
        score = None
        if isinstance(model, str):
            reasons.append(f"{node}: {model}")
            scores.append(None)
            continue
        try:
            norms = model.norms(inputs)
        except (ValueError, np.linalg.LinAlgError) as error:
            reason = f"KCDC solve failed: {error}"
            reasons.append(f"{node}: {reason}")
            diagnostics.append(diagnostic(
                sample, node, "kcdc_prediction_failure", unit_id=str(fields["unit_id"]),
                path=record.path, reason=reason,
            ))
        else:
            invalid = np.flatnonzero(~np.isfinite(norms))
            if len(invalid):
                reason = "invalid KCDC squared embedding norm"
                reasons.append(f"{node}: {reason}")
                for index in invalid:
                    diagnostics.append(diagnostic(
                        sample, node, "kcdc_prediction_failure", unit_id=str(fields["unit_id"]),
                        path=record.path, line=int(record.lines[index]), reason=reason,
                    ))
            else:
                score = float(np.var(norms))
        scores.append(score)
    return direction_row(fields, KCDC, None, scores[0], scores[1], reasons)


def score_unit(
    record: TrialFile, unit_id: str, sample: TrainingSample, rej: dict[str, MeanResult | KernelFit],
    kcdc: tuple[KCDCModel | str, KCDCModel | str], diagnostics: list[Row],
    k_values: tuple[int, ...],
) -> tuple[list[Row], list[Row]]:
    fields = unit_fields(record, unit_id, sample)
    q1, median, q3 = np.quantile(distance(record.x, record.y), [.25, .5, .75])
    fields.update(localization_error_q1_rad=float(q1), localization_error_median_rad=float(median),
                  localization_error_q3_rad=float(q3))
    directions = [_kcdc_direction(fields, record, sample, kcdc, diagnostics)]
    components = []
    for node, inputs, observed in zip(
        NODES, (record.x, record.x, record.y, record.y), (record.x, record.y, record.y, record.x)
    ):
        components.extend(_local_components(fields, record, sample, node, rej[node], inputs,
                                            observed, k_values, diagnostics))
    for k in k_values:
        directions.extend(_rej_directions(fields, [row for row in components if row["k"] == k], k))
    return directions, components
