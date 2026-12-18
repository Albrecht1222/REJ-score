"""Score the two directed graphs on one held-out listener or block."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from Ablation_Study.syn_s2_common import Config, Row, knn_entropy, log_jacobian
from real_data_baselines import huang, kcdc

from .data import FloatArray, TrialFile
from .geometry import BASE, CUT_MARGIN, RESIDUAL_NORM_TOL, MeanResult, distance, transported_residuals
from .models import HuangPair, KCDCModel, KernelFit, NODES, TrainingSample, diagnostic

FULL_REJ = "Full REJ"
KCDC = "KCDC"
METHODS = (FULL_REJ, KCDC, huang.CV_LIKELIHOOD)
SCORE_UNITS = {
    FULL_REJ: "nats",
    KCDC: "embedding norm variance",
    huang.CV_LIKELIHOOD: "held-out negative log likelihood",
}
DIRECTIONS = ("forward", "reverse", "tie", "unscorable")
REJ_TOL = 1e-8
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
    q1, median, q3 = np.quantile(distance(record.x, record.y), [.25, .5, .75])
    return dict(
        phase=record.phase, unit_id=unit_id, group=record.group, listener_id=record.listener_id,
        pair_id=unit_id if record.phase == "blocks" else None,
        training_source=sample.source, scoring_file=record.path,
        training_rows=len(sample.x), scoring_rows=len(record.x),
        localization_error_q1_rad=float(q1), localization_error_median_rad=float(median),
        localization_error_q3_rad=float(q3),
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
    if method == huang.CV_LIKELIHOOD:
        tolerance = huang.tolerance(forward, reverse) if delta is not None else None
    else:
        tolerance = kcdc.SCORE_TOL if method == KCDC else REJ_TOL
    direction = "unscorable" if tolerance is None else classification(delta, tolerance)
    return dict(
        **fields, method=method, k=k,
        score_units=SCORE_UNITS[method], tolerance=tolerance,
        score_forward=forward, score_reverse=reverse, delta=delta, direction=direction,
        strict_correct=int(direction == "forward"), failure_reason="; ".join(dict.fromkeys(reasons)) or None,
    )


def _rej_direction(fields: Row, local: list[Row], k: int) -> Row:
    reasons = [f"{row['node']}: {row['failure_reason']}" for row in local if row["failure_reason"]]
    x_root, conditional_y, y_root, conditional_x = (
        None if row["entropy"] is None else row["entropy"] - row["mean_log_jacobian"]
        for row in local
    )
    forward = None if x_root is None or conditional_y is None else x_root + conditional_y
    reverse = None if y_root is None or conditional_x is None else y_root + conditional_x
    return direction_row(fields, FULL_REJ, k, forward, reverse, reasons)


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


def score_rej(
    record: TrialFile, fields: Row, sample: TrainingSample,
    rej: dict[str, MeanResult | KernelFit], diagnostics: list[Row],
    k_values: tuple[int, ...],
) -> tuple[list[Row], list[Row]]:
    directions = []
    components = []
    for node, inputs, observed in zip(
        NODES, (record.x, record.x, record.y, record.y), (record.x, record.y, record.y, record.x)
    ):
        components.extend(_local_components(fields, record, sample, node, rej[node], inputs,
                                            observed, k_values, diagnostics))
    for k in k_values:
        directions.append(_rej_direction(fields, [row for row in components if row["k"] == k], k))
    return directions, components


def score_unit(
    record: TrialFile, unit_id: str, sample: TrainingSample, rej: dict[str, MeanResult | KernelFit],
    embeddings: tuple[KCDCModel | str, KCDCModel | str], cv: HuangPair | str, diagnostics: list[Row],
    k: int,
) -> tuple[list[Row], list[Row]]:
    fields = unit_fields(record, unit_id, sample)
    directions, components = score_rej(record, fields, sample, rej, diagnostics, (k,))
    directions.append(_kcdc_direction(fields, record, sample, embeddings, diagnostics))

    cv_fields = dict(x_root=None, y_given_x=None, y_root=None, x_given_y=None,
                     width_x=None, width_y=None, degenerate_blocks=None)
    for row in directions:
        row.update(cv_fields)
    forward = reverse = None
    reasons = []
    if isinstance(cv, str):
        reasons.append(cv)
    else:
        cv_fields.update(width_x=cv.x.width, width_y=cv.y.width,
                         degenerate_blocks=",".join(name for name, block in (("X", cv.x), ("Y", cv.y))
                                                    if block.width is None))
        try:
            x_root, y_given_x, y_root, x_given_y = cv.losses(record)
            cv_fields.update(x_root=x_root, y_given_x=y_given_x, y_root=y_root, x_given_y=x_given_y)
            forward = x_root + y_given_x
            reverse = y_root + x_given_y
        except (ValueError, np.linalg.LinAlgError) as error:
            reasons.append(f"{huang.CV_LIKELIHOOD} evaluation failed: {error}")
            diagnostics.append(diagnostic(sample, "X,Y", "huang_score_failure", unit_id=unit_id,
                                          path=record.path, reason=reasons[0]))
    directions.append(direction_row({**fields, **cv_fields}, huang.CV_LIKELIHOOD, None,
                                    forward, reverse, reasons))
    return directions, components
