"""Frozen Light Tunnel design, CSV validation, and source-row splits."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from Ablation_Study.syn_s2_common import Row

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]
Parents = tuple[str, ...]
LocalKey = tuple[str, Parents]

COLORS = {"white": (1, 1, 1), "red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1)}
LEVELS = (64, 128, 255)
CONDITIONS = tuple(f"{color}_{level}" for color in COLORS for level in LEVELS)
N_ROWS = 1000
OUTER_FOLDS = 5
INNER_FOLDS = 3
COMMANDS = {"A1": "pol_1", "A2": "pol_2"}
SENSORS = {"M1": ("angle_1", 507, 1023), "M2": ("angle_2", 512, 1023),
           "V": ("vis_3", 0, 65535)}
ANGLE_NODES = frozenset((*COMMANDS, "M1", "M2"))
POT_RANGE_DEG = 720
CONTROLS = {"v_angle_1": 5, "v_angle_2": 5, "osr_angle_1": 8, "osr_angle_2": 8}


@dataclass(frozen=True)
class Edit:
    id: str
    task: str
    child: str
    reference: Parents
    edited: Parents
    label: str


EDITS = (
    Edit("add_A2_to_M1", "WPA", "M1", ("A1",), ("A1", "A2"), "+ A2 → M1"),
    Edit("add_A1_to_M2", "WPA", "M2", ("A2",), ("A1", "A2"), "+ A1 → M2"),
    Edit("drop_A1_from_M1", "CPD", "M1", ("A1",), (), "− A1 → M1"),
    Edit("drop_A2_from_M2", "CPD", "M2", ("A2",), (), "− A2 → M2"),
    Edit("drop_A1_from_V", "CPD", "V", ("A1", "A2"), ("A2",), "− A1 → V"),
    Edit("drop_A2_from_V", "CPD", "V", ("A1", "A2"), ("A1",), "− A2 → V"),
)
LOCAL_KEYS = tuple(sorted({(edit.child, parents) for edit in EDITS
                           for parents in (edit.reference, edit.edited)}))


class Fold(NamedTuple):
    train: IndexArray
    held_out: IndexArray


def blocked_folds(indices: IndexArray, splits: int) -> tuple[Fold, ...]:
    """Keep the input indices in source order, including any gap in that order."""
    blocks = np.array_split(indices, splits)
    return tuple(
        Fold(np.concatenate(blocks[:index] + blocks[index + 1:]), held_out)
        for index, held_out in enumerate(blocks)
    )


def calibrate_angle(raw: FloatArray, zero: int, upper: int) -> FloatArray:
    return np.deg2rad((raw - zero) * (POT_RANGE_DEG / upper))


def _spacing(values: FloatArray) -> tuple[int, float | None]:
    distinct = np.unique(values)
    minimum = float(np.diff(distinct).min()) if len(distinct) > 1 else None
    return len(distinct), minimum


def load_condition(condition: str, path: Path) -> tuple[dict[str, FloatArray], Row]:
    """Return calibrated data in CSV order and diagnostics in raw sensor units."""
    reader = csv.DictReader(StringIO(path.read_text(encoding="utf-8-sig"), newline=""))
    color, level = condition.split("_")
    rgb = dict(zip(("red", "green", "blue"),
                   (int(level) * channel for channel in COLORS[color])))
    expected = {**CONTROLS, **rgb}
    numeric_columns = ("timestamp", "counter", *expected, *COMMANDS.values(),
                       *(column for column, _, _ in SENSORS.values()))
    required = {"config", *numeric_columns}
    missing = required.difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    raw_rows = []
    for index, row in enumerate(reader):
        line = reader.line_num
        if line != index + 2 or None in row or None in row.values():
            raise ValueError(f"{path}:{line}: expected one complete record per source line")
        if row["config"] != "standard":
            raise ValueError(f"{path}:{line}: expected config=standard")
        try:
            raw_rows.append([float(row[column]) for column in numeric_columns])
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: invalid numeric field") from exc
    if len(raw_rows) != N_ROWS:
        raise ValueError(f"{path}: expected {N_ROWS} rows, got {len(raw_rows)}")

    values = np.asarray(raw_rows, dtype=np.float64)
    invalid = np.argwhere(~np.isfinite(values))
    if invalid.size:
        index, col = invalid[0]
        raise ValueError(f"{path}:{index + 2}: nonfinite {numeric_columns[col]}")
    columns = dict(zip(numeric_columns, values.T))
    if not np.array_equal(columns["counter"], np.arange(N_ROWS)):
        raise ValueError(f"{path}: counter must run from 0 to {N_ROWS - 1}")
    if np.any(np.diff(columns["timestamp"]) <= 0):
        raise ValueError(f"{path}: timestamps must be strictly increasing")
    for column, value in expected.items():
        if np.any(columns[column] != value):
            raise ValueError(f"{path}: expected {column}={value} on every row")

    audit: Row = dict(
        condition=condition, file=path.name, rows=N_ROWS,
        first_source_line=2, last_source_line=N_ROWS + 1, config="standard",
        counter_sequential=1, timestamp_strictly_increasing=1,
        first_timestamp=float(columns["timestamp"][0]),
        last_timestamp=float(columns["timestamp"][-1]), **expected,
    )
    nodes = {}
    for node, column in COMMANDS.items():
        raw = columns[column]
        count, minimum = _spacing(raw)
        audit.update({
            f"{column}_unique": count, f"{column}_min_positive_gap_deg": minimum,
            f"{column}_min_deg": float(raw.min()), f"{column}_max_deg": float(raw.max()),
        })
        nodes[node] = np.deg2rad(raw)
    for node, (column, zero, upper) in SENSORS.items():
        raw = columns[column]
        count, minimum = _spacing(raw)
        at_lower = int(np.count_nonzero(raw == 0))
        at_upper = int(np.count_nonzero(raw == upper))
        audit.update({
            f"{column}_unique": count, f"{column}_min_positive_gap": minimum,
            f"{column}_lower_count": at_lower, f"{column}_lower_rate": at_lower / N_ROWS,
            f"{column}_upper_count": at_upper, f"{column}_upper_rate": at_upper / N_ROWS,
        })
        nodes[node] = calibrate_angle(raw, zero, upper) if node in ANGLE_NODES else raw
    return nodes, audit
