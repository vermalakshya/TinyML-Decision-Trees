"""Finds, checks, reads and splits the recordings of a dataset.

A recording is one .csv file with a column per signal. A header is optional. Columns with "time" in their name are left out.

    classification             <dataset>/<class>/<recording>.csv
    regression, forecasting    <dataset>/<recording>.csv

TensorLab's layout, with everything inside a classes/ or files/ folder, works too.
"""

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import UserError

SPLITS = ("train", "val", "test")
ANNOTATIONS = "annotations"
SEED = 42       # the same files give the same split in every run


@dataclass(frozen=True)
class Recording:
    """A recording, or with within_files the part of it that belongs to one split."""

    name: str               # path inside the dataset, such as class_0/recording_01.csv
    label: int | None       # index in Dataset.classes, only for classification
    samples: np.ndarray     # [rows, columns]


@dataclass(frozen=True)
class Dataset:
    classes: tuple[str, ...]                # empty unless the task is classification
    columns: int
    splits: dict[str, list[Recording]]      # keys: SPLITS


def load_dataset(folder: Path, task: str, split: str, ratio: tuple[float, float, float] | None) -> Dataset:
    """Read a dataset and divide it into train, val and test."""
    if not folder.is_dir():
        raise UserError(f"missing dataset {folder.as_posix()}")
    layout = folder / ("classes" if task == "classification" else "files")
    base = layout if layout.is_dir() else folder
    groups = _find_classes(base) if task == "classification" else {"": _find_files(base)}
    classes = tuple(name for name in groups if name)
    if split != "annotations" and (folder / ANNOTATIONS).is_dir():
        print(f"warning: {ANNOTATIONS} folder ignored, split is {split}", file=sys.stderr)

    if split == "amongst_files":
        files = _split_files(groups, ratio)
    elif split == "annotations":
        files = _split_by_lists(folder / ANNOTATIONS, base, groups)
    else:
        files = {"all": sum(groups.values(), [])}

    recordings = {
        name: [_read_recording(file, base, classes) for file in members]
        for name, members in files.items()
    }
    columns = _count_columns(sum(recordings.values(), []), task)
    if split == "within_files":
        recordings = _split_rows(recordings["all"], ratio)
    return Dataset(classes, columns, recordings)


# Finding files

def _find_classes(base: Path) -> dict[str, list[Path]]:
    names = sorted(
        entry.name for entry in base.iterdir()
        if entry.is_dir() and entry.name != ANNOTATIONS and not entry.name.startswith(".")
    )
    if len(names) < 2:
        raise UserError(f"fewer than 2 classes in {base.as_posix()}")
    return {name: _find_files(base / name) for name in names}


def _find_files(folder: Path) -> list[Path]:
    entries = [entry for entry in sorted(folder.iterdir()) if not entry.name.startswith(".")]
    files = [entry for entry in entries if entry.is_file()]
    recordings = [file for file in files if file.suffix.lower() == ".csv"]
    if not recordings:
        raise UserError(f"no .csv files in {folder.as_posix()}")
    if len(recordings) < len(files):
        print(f"warning: only .csv files used in {folder.as_posix()}", file=sys.stderr)
    if any(entry.is_dir() and entry.name != ANNOTATIONS for entry in entries):
        print(f"warning: subfolders ignored in {folder.as_posix()}", file=sys.stderr)
    return recordings


# Splitting

def _split_files(groups: dict[str, list[Path]], ratio: tuple[float, float, float]) -> dict[str, list[Path]]:
    """Whole files, with the same shares in every class."""
    splits = {name: [] for name in SPLITS}
    for group in groups.values():
        if len(group) < len(SPLITS):
            raise UserError(f"too few files in {group[0].parent.as_posix()}, use within_files")
        shuffled = random.Random(SEED).sample(group, len(group))
        for name, part in zip(SPLITS, _parts(len(group), ratio)):
            splits[name] += sorted(shuffled[part])
    return splits


def _split_rows(recordings: list[Recording], ratio: tuple[float, float, float]) -> dict[str, list[Recording]]:
    """Every recording cut in time order."""
    splits = {name: [] for name in SPLITS}
    for recording in recordings:
        rows = len(recording.samples)
        if rows < len(SPLITS):
            raise UserError(f"too few rows in {recording.name}")
        for name, part in zip(SPLITS, _parts(rows, ratio)):
            splits[name].append(Recording(recording.name, recording.label, recording.samples[part]))
    return splits


def _parts(count: int, ratio: tuple[float, float, float]) -> tuple[slice, slice, slice]:
    """Divide `count` items (3 or more) by the ratio, with at least one item in every part."""
    train, val, _ = ratio
    first = min(max(round(count * train), 1), count - 2)
    second = min(max(round(count * (train + val)), first + 1), count - 1)
    return slice(0, first), slice(first, second), slice(second, count)


def _split_by_lists(folder: Path, base: Path, groups: dict[str, list[Path]]) -> dict[str, list[Path]]:
    """The files listed in instances_train_list.txt, instances_val_list.txt and instances_test_list.txt."""
    known = {file.relative_to(base).as_posix(): file for group in groups.values() for file in group}
    splits, seen = {}, set()
    for split in SPLITS:
        path = folder / f"instances_{split}_list.txt"
        if not path.is_file():
            raise UserError(f"missing {path.name}")
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        names = [line.strip().replace("\\", "/") for line in lines if line.strip()]
        if not names:
            raise UserError(f"empty {path.name}")
        for name in names:
            if name not in known:
                raise UserError(f"missing recording {name}")
            if name in seen:
                raise UserError(f"{name} listed twice")
            seen.add(name)
        splits[split] = [known[name] for name in names]
    for label, group in groups.items():
        if not set(group) & set(splits["train"]):
            raise UserError(f"no train files for {label}")
    if len(seen) < len(known):
        print(f"warning: {len(known) - len(seen)} recordings ignored, not in the lists", file=sys.stderr)
    return splits


# Reading

def _read_recording(file: Path, base: Path, classes: tuple[str, ...]) -> Recording:
    name = file.relative_to(base).as_posix()
    label = classes.index(file.parent.name) if classes else None
    return Recording(name, label, _read_csv(file, name))


def _read_csv(path: Path, name: str) -> np.ndarray:
    try:
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        raise UserError(f"cannot read {name}") from None
    first = next((number for number, line in enumerate(lines) if line.strip()), None)
    if first is None:
        raise UserError(f"no data in {name}")

    cells = [cell.strip(' "') for cell in lines[first].split(",")]
    signals = [index for index, cell in enumerate(cells) if "time" not in cell.lower()]
    if not signals:
        raise UserError(f"no signal columns in {name}")
    if not _is_number(cells[signals[0]]):       # a header
        if "" in cells:
            raise UserError(f"unnamed column in {name}")
        first += 1

    rows = [line for line in lines[first:] if line.strip()]
    if not rows:
        raise UserError(f"no data in {name}")
    try:
        if any(row.count(",") != len(cells) - 1 for row in rows):
            raise ValueError
        samples = np.loadtxt(rows, delimiter=",", usecols=signals, ndmin=2, comments=None, quotechar='"')
        if not np.isfinite(samples).all():
            raise ValueError
    except ValueError:
        raise UserError(f"invalid data in {name}{_first_bad_line(lines, first, len(cells), signals)}") from None
    return samples


def _first_bad_line(lines: list[str], start: int, width: int, signals: list[int]) -> str:
    for number, line in enumerate(lines[start:], start + 1):
        cells = [cell.strip(' "') for cell in line.split(",")]
        if line.strip() and (len(cells) != width or not all(_is_finite(cells[index]) for index in signals)):
            return f", line {number}"
    return ""


def _count_columns(recordings: list[Recording], task: str) -> int:
    columns = recordings[0].samples.shape[1]
    for recording in recordings:
        found = recording.samples.shape[1]
        if found != columns:
            raise UserError(f"{found} columns in {recording.name}, expected {columns}")
    if task == "regression" and columns < 2:
        raise UserError("regression needs a signal and a target column")
    return columns


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _is_finite(text: str) -> bool:
    return _is_number(text) and math.isfinite(float(text))
