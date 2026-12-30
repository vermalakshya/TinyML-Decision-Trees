"""Makes test_vector.c: rows of the dataset with the output the chip must give, in the format of the SDK's AI examples.

There are four sets, and only the first one is active. Set 0 is the row of the whole dataset that needs the most questions,
for measuring the worst-case CPU cycles. Sets 1 to 3 are random test rows, of different classes if possible. Shared trees ask
the same number of questions for every row, so there set 0 is one more random test row.
"""

from dataclasses import dataclass
from itertools import cycle, islice

import numpy as np

from ..experiment import Experiment
from ..features.timeseries import PRESETS, RawWindow, Table
from ..models.tree_model import Tree, TreeModel
from ..preprocessing.data_loader import SPLITS, Dataset
from .model_code import TEMPLATES, returns_class

SETS = 4
SEED = 0
CANDIDATES = 200        # rows to choose one from
CHANGES = 8             # how often each of them is changed a little
CHANGE = 1e-3           # as a share of the spread of a feature


@dataclass(frozen=True)
class VectorSet:
    recording: str
    about: str
    raw: np.ndarray         # the samples of the newest frame, all of the first signal, then of the second, ...
    features: np.ndarray    # the input of predict()
    output: np.ndarray      # what predict() must give: a class number, or all it writes into `output`


def make_test_vector(model: TreeModel, tables: dict[str, Table], dataset: Dataset, experiment: Experiment) -> str:
    features = experiment.features
    frame_size = features.frame_size if isinstance(features, RawWindow) else PRESETS[features]["frame_size"]
    sets = [_make_set(model, tables[split], dataset, split, row, frame_size) for split, row in _choose_rows(model, tables)]
    return TEMPLATES.get_template("test_vector.c").render(
        name=experiment.name, preset=not isinstance(features, RawWindow), sets=sets, same_questions=bool(model.view),
    )


def _make_set(model: TreeModel, table: Table, dataset: Dataset, split: str, row: int, frame_size: int) -> VectorSet:
    number, start = table.source[row]
    recording = dataset.splits[split][number]
    signals = model.shape[0]        # without the target column of regression
    about = f"{split} row {row}"
    return VectorSet(
        recording=recording.name,
        about=f"Class: {dataset.classes[recording.label]} ({about})" if dataset.classes else about,
        raw=recording.samples[start:start + frame_size, :signals].T.ravel().astype(np.float32),
        features=table.features[row],
        output=_output(model, table.features[[row]]),
    )


def _output(model: TreeModel, row: np.ndarray) -> np.ndarray:
    """What predict() of model.c returns, or writes into `output`."""
    if model.task != "classification" or returns_class(model):
        return model.predict(row).ravel()
    scores = model.scores(row)[0] * 2.0**-model.shift
    return np.float32(scores if len(scores) > 1 else [0, *scores])


# Choosing the rows

def _choose_rows(model: TreeModel, tables: dict[str, Table]) -> list[tuple[str, int]]:
    """The split and the row of every set."""
    rng, targets = np.random.default_rng(SEED), tables["test"].targets
    groups = [np.arange(len(targets))]
    if model.task == "classification":
        groups = [np.flatnonzero(targets == label) for label in rng.permutation(np.unique(targets))]
    chosen = []
    for group in islice(cycle(groups), SETS if model.view else SETS - 1):
        unused = np.setdiff1d(group, chosen)
        chosen.append(_steadiest(model, tables["test"], unused if len(unused) else group, rng))
    rows = [("test", row) for row in chosen]
    return rows if model.view else [_deepest(model, tables, rng), *rows]


def _deepest(model: TreeModel, tables: dict[str, Table], rng: np.random.Generator) -> tuple[str, int]:
    """The row that needs the most questions."""
    asked = {split: _questions_asked(model, tables[split].features) for split in SPLITS}
    split = max(SPLITS, key=lambda name: asked[name].max())
    return split, _steadiest(model, tables[split], np.flatnonzero(asked[split] == asked[split].max()), rng)


def _questions_asked(model: TreeModel, features: np.ndarray) -> np.ndarray:
    return sum((_depths(tree)[tree.leaves(features)] for tree in model.trees), np.zeros(len(features), np.int64))


def _depths(tree: Tree) -> np.ndarray:
    """How many questions come before every node."""
    depths, waiting = np.zeros(len(tree.feature), np.int64), [0]
    while waiting:
        node = waiting.pop()
        if tree.feature[node] >= 0:
            children = [tree.left[node], tree.right[node]]
            depths[children] = depths[node] + 1
            waiting += children
    return depths


def _steadiest(model: TreeModel, table: Table, rows: np.ndarray, rng: np.random.Generator) -> int:
    """A random row whose scores stay the same when its features change a little.

    The features that the chip calculates differ from Python's in the last digits. Close to a threshold that would give
    another answer.
    """
    rows = rng.permutation(rows)[:CANDIDATES]
    features = table.features[rows]
    scores, spread = model.scores(features), table.features.std(axis=0, dtype=np.float64)
    difference = np.zeros(len(rows))
    for _ in range(CHANGES):
        changed = features + CHANGE * spread * rng.choice([-1, 1], features.shape)
        difference += np.abs(model.scores(changed.astype(np.float32)) - scores).sum(axis=1)
    return int(rows[difference.argmin()])
