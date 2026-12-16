"""Load and verify the frozen sound-localization inputs and splits."""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from io import StringIO
from pathlib import Path, PurePosixPath

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).resolve().with_name("input_manifest.csv")
DATA_DIR = ROOT / "dataset/sound_localization"
SEED = 20261121
N_FOLDS = 3
GROUPS = {
    "Active Listening": (11, ("0008", "0006", "0005", "0010")),
    "Control": (9, ("PH", "AG", "JZ")),
    "Gamified": (7, ("0013", "0009")),
    "Non-gamified": (9, ("0002", "0012", "0010")),
}
TRAINING_GROUP = "Non-gamified"
FILE_PATTERN = re.compile(
    r".+_(Evaluation|TrainingNonGamified)_(\d{2}-\d{2}-\d{4}_\d{2}-\d{2}-\d{2})\.csv"
)
ANGLE_FIELDS = ("Target Azimuth", "Target Elevation", "Response Azimuth", "Response Elevation")
Listener = tuple[str, str]


@dataclass(frozen=True)
class TrialFile:
    path: str
    sha256: str
    group: str
    listener_id: str
    timestamp: datetime
    phase: str
    total_rows: int
    hrtf_counts: Counter[int]
    x: FloatArray
    y: FloatArray
    lines: IntArray

    @property
    def listener(self) -> Listener:
        return self.group, self.listener_id


@dataclass(frozen=True)
class BlockPair:
    pair_id: str
    fit: TrialFile
    score: TrialFile


@dataclass(frozen=True)
class Dataset:
    files: tuple[TrialFile, ...]
    development: tuple[TrialFile, ...]
    holdout: tuple[TrialFile, ...]
    inner_folds: dict[Listener, int]
    pairs: tuple[BlockPair, ...]
    incomplete_paths: frozenset[str]


def unit_vectors(azimuth: FloatArray, elevation: FloatArray) -> FloatArray:
    elevation = np.where(elevation > 90., elevation - 360., elevation)
    if not (np.isfinite(azimuth).all() and np.isfinite(elevation).all()):
        raise ValueError("Nonfinite angle")
    if np.any(np.abs(elevation) > 90.):
        raise ValueError("Elevation outside [-90, 90] after conversion")
    azimuth_rad = np.deg2rad(np.remainder(azimuth, 360.))
    elevation_rad = np.deg2rad(elevation)
    pole = np.abs(elevation) == 90.
    horizontal = np.cos(elevation_rad)
    x = np.where(pole, 0., horizontal * np.cos(azimuth_rad))
    y = np.where(pole, 0., horizontal * np.sin(azimuth_rad))
    return np.stack((x, y, np.sin(elevation_rad)), axis=-1)


def parse_file(data_dir: Path, relative_path: str) -> TrialFile:
    path = PurePosixPath(relative_path)
    match = FILE_PATTERN.fullmatch(path.name)
    if (path.is_absolute() or ".." in path.parts or len(path.parts) != 3
            or path.parts[0] not in GROUPS or not match):
        raise ValueError(f"Invalid input path: {relative_path}")
    group, listener_id, _ = path.parts
    stage, stamp = match.groups()
    try:
        timestamp = datetime.strptime(stamp, "%d-%m-%Y_%H-%M-%S")
    except ValueError as error:
        raise ValueError(f"{relative_path}: invalid experiment timestamp {stamp}") from error
    phase = "primary" if stage == "Evaluation" else "blocks"
    if phase == "blocks" and group != TRAINING_GROUP:
        raise ValueError(f"Training block outside {TRAINING_GROUP}: {relative_path}")

    payload = (data_dir / path).read_bytes()
    reader = csv.reader(StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    fields = [name.strip() for name in next(reader, [])]
    required = {"HRTF Index", *ANGLE_FIELDS}
    if phase == "primary":
        required.add("Stimulus Index")
    if missing := required.difference(fields):
        raise ValueError(f"{relative_path}:1: missing columns {sorted(missing)}")
    if len(set(fields)) != len(fields):
        raise ValueError(f"{relative_path}:1: duplicate columns")
    columns = {name: fields.index(name) for name in required}
    counts: Counter[int] = Counter()
    kept = []
    lines = []
    for row in reader:
        try:
            if len(row) != len(fields):
                raise ValueError(f"Expected {len(fields)} fields, found {len(row)}")
            index = int(row[columns["HRTF Index"]])
            counts[index] += 1
            angles = [float(row[columns[name]]) for name in ANGLE_FIELDS]
            if not np.isfinite(angles).all():
                raise ValueError("Nonfinite angle")
            for elevation in angles[1::2]:
                converted = elevation - 360. if elevation > 90. else elevation
                if not -90. <= converted <= 90.:
                    raise ValueError("Elevation outside [-90, 90] after conversion")
            if index == 6:
                if phase == "primary" and int(row[columns["Stimulus Index"]]) != 1:
                    raise ValueError("Expected Stimulus Index 1 for HRTF 6")
                kept.append(angles)
                lines.append(reader.line_num)
        except ValueError as error:
            raise ValueError(f"{relative_path}:{reader.line_num}: {error}") from error
    if phase == "primary" and counts != {6: 36, 9: 12}:
        raise ValueError(f"{relative_path}: expected HRTF counts {{6: 36, 9: 12}}, got {dict(counts)}")
    if phase == "blocks" and (set(counts) != {6} or not kept):
        raise ValueError(f"{relative_path}: expected training rows with HRTF 6, got {dict(counts)}")
    angles = np.asarray(kept, dtype=np.float64)
    return TrialFile(
        relative_path, sha256(payload).hexdigest(), group, listener_id, timestamp, phase,
        counts.total(), counts, unit_vectors(angles[:, 0], angles[:, 1]),
        unit_vectors(angles[:, 2], angles[:, 3]), np.asarray(lines, dtype=np.intp),
    )


def primary_split(files: list[TrialFile]) -> tuple[
    tuple[TrialFile, ...], tuple[TrialFile, ...], dict[Listener, int]
]:
    by_group: dict[str, list[TrialFile]] = defaultdict(list)
    for record in files:
        by_group[record.group].append(record)
    development_listeners = set()
    holdout = []
    for group, (count, expected_ids) in GROUPS.items():
        records = by_group[group]
        if len(records) != count or len({record.listener for record in records}) != count:
            raise ValueError(f"{group}: expected {count} distinct initial evaluation listeners")
        ranked = sorted(records, key=lambda row: sha256(
            f"{SEED}|{row.group}|{row.listener_id}".encode("utf-8")
        ).digest())
        selected = ranked[:len(expected_ids)]
        if tuple(row.listener_id for row in selected) != expected_ids:
            raise ValueError(f"{group}: frozen development split mismatch")
        development_listeners.update(row.listener for row in selected)
        holdout.extend(sorted(ranked[len(selected):], key=lambda row: row.listener_id))

    ranked_listeners = sorted(development_listeners, key=lambda listener: sha256(
        f"inner|{SEED}|{listener[0]}|{listener[1]}".encode("utf-8")
    ).digest())
    folds = {listener: index % N_FOLDS for index, listener in enumerate(ranked_listeners)}
    development = tuple(row for row in files if row.listener in folds)
    return development, tuple(holdout), folds


def training_pairs(files: list[TrialFile]) -> tuple[tuple[BlockPair, ...], frozenset[str]]:
    days: dict[tuple[Listener, date], list[TrialFile]] = defaultdict(list)
    for record in files:
        days[record.listener, record.timestamp.date()].append(record)
    pairs = []
    incomplete = set()
    for (listener, day), records in sorted(days.items()):
        blocks = sorted(records, key=lambda row: row.timestamp)
        if len({row.timestamp for row in blocks}) != len(blocks):
            raise ValueError(f"{listener}, {day}: duplicate training timestamp")
        if len(blocks) != N_FOLDS:
            if listener != (TRAINING_GROUP, "0005") or day != date(2016, 2, 4) or [
                len(row.x) for row in blocks
            ] != [90, 97]:
                raise ValueError(f"{listener}, {day}: unexpected incomplete listener-day")
            incomplete.update(row.path for row in blocks)
            continue
        for first, (fit, score) in enumerate(zip(blocks, blocks[1:]), 1):
            pair_id = f"{listener[0]}/{listener[1]}/{day}/B{first}-B{first + 1}"
            pairs.append(BlockPair(pair_id, fit, score))

    counts = Counter(pair.fit.listener_id for pair in pairs)
    actual = (
        len(files), sum(len(row.x) for row in files), len(days), len(incomplete), len(pairs),
        sum(len(pair.fit.x) for pair in pairs), sum(len(pair.score.x) for pair in pairs),
    )
    expected = (80, 8210, 27, 2, 52, 5296, 5406)
    if actual != expected or len(counts) != 9 or counts.pop("0005", 0) != 4 or set(counts.values()) != {6}:
        raise ValueError(f"Frozen training design mismatch. Expected {expected}, got {actual}")
    return tuple(pairs), frozenset(incomplete)


def read_manifest(manifest: Path) -> dict[str, tuple[int, str]]:
    """Read expected row counts and checksums in the original trial-file order."""
    expected: dict[str, tuple[int, str]] = {}
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        try:
            if next(reader, None) != ["path", "total_rows", "sha256"]:
                raise ValueError(f"{manifest}: expected columns path,total_rows,sha256")
            for row in reader:
                if len(row) != 3:
                    raise ValueError(f"{manifest}:{reader.line_num}: expected three columns")
                path, count, digest = row
                if path in expected:
                    raise ValueError(f"{manifest}:{reader.line_num}: duplicate path {path}")
                if not path or not count.isdecimal() or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(f"{manifest}:{reader.line_num}: invalid path, row count or SHA-256")
                expected[path] = int(count), digest
        except csv.Error as exc:
            raise ValueError(f"{manifest}:{reader.line_num}: {exc}") from exc
    return expected


def load_dataset(data_dir: Path = DATA_DIR, manifest: Path = MANIFEST) -> Dataset:
    records = []
    issues = []
    for path, (count, digest) in read_manifest(manifest).items():
        try:
            record = parse_file(data_dir, path)
            if record.total_rows != count:
                raise ValueError(f"{path}: expected {count} rows, found {record.total_rows}")
            if record.sha256 != digest:
                raise ValueError(f"{path}: expected SHA-256 {digest}, found {record.sha256}")
            records.append(record)
        except (csv.Error, UnicodeDecodeError) as error:
            issues.append(f"{path}: {error}")
        except (ValueError, OSError) as error:
            issues.append(str(error))
    if issues:
        raise ValueError("Input audit failed:\n" + "\n".join(issues))
    # The order of the training observations breaks ties between equal kernel weights.
    order = [(row.phase == "blocks", row.listener, row.timestamp) for row in records]
    if order != sorted(order):
        raise ValueError(f"{manifest}: expected evaluations before training blocks, ordered by listener and time")
    development, holdout, folds = primary_split([row for row in records if row.phase == "primary"])
    pairs, incomplete = training_pairs([row for row in records if row.phase == "blocks"])
    return Dataset(tuple(records), development, holdout, folds, pairs, incomplete)
