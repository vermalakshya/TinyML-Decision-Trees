"""Shared gradient boosting: the same trees run at several positions of the window, and all their scores are added up.

A tree sees `frames_per_tree` frames. All trees run at the first position, then a few frames later, and so on. So a pattern is
found wherever it is in the window. A row reaches one leaf of a tree at every position, so the leaf scores are fitted to that
sum.

train() is the shared version of normal boosting, and train_compressed() that of compressed classification.
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from ...features.timeseries import Table
from ..tree_model import SEED, TreeModel, make_tree, round_half_away, task_of, whole_number_model
from .compressed import L2, bin_features, group_leaves, probabilities, round_scores, tree_from_bins

VIEWS = 20_000                  # positions of training rows that choose the questions of one tree, drawn anew for every tree


class _Windows:
    """The training rows as the trees see them: at several positions, and in bins."""

    def __init__(self, table: Table, settings: dict, rng: np.random.Generator) -> None:
        _, frames, values = table.shape
        seen = settings["frames_per_tree"]
        hop = -(-seen // 3)     # frames between two positions, so that they overlap by two thirds
        self.positions, self.step = (frames - seen) // hop + 1, hop * values
        self.inputs = np.arange(table.features.shape[1]).reshape(table.shape)[:, :seen].ravel()     # at the first position
        self.edges, self.bins = _bin_frames(table.features, table.shape, rng)
        self.settings, self.rng = settings, rng

    def grow(self, gradient: np.ndarray) -> tuple:
        """A scikit-learn tree, the leaf of every row at every position, and how often each row reaches each leaf."""
        choices = len(gradient) * self.positions
        rows, position = np.divmod(self.rng.choice(choices, min(choices, VIEWS), replace=False), self.positions)
        tree = DecisionTreeRegressor(
            max_depth=self.settings["depth"],
            min_samples_leaf=self.settings["min_rows_per_leaf"],
            max_features=0.5,
            random_state=int(self.rng.integers(2**31)),
        ).fit(self.bins[rows[:, None], self.inputs + self.step * position[:, None]], -gradient[rows]).tree_
        node = np.stack([tree.apply(self.bins[:, self.inputs + self.step * place]) for place in range(self.positions)], axis=1)
        leaf = np.searchsorted(np.flatnonzero(tree.children_left < 0), node)
        visits = np.stack([(leaf == number).sum(axis=1) for number in range(tree.n_leaves)], axis=1).astype(float)
        return tree, leaf, visits


def train(table: Table, settings: dict) -> TreeModel:
    """A round grows one tree per class, or a single tree for two classes and for regression."""
    task, targets = task_of(table.targets), table.targets
    windows = _Windows(table, settings, np.random.default_rng(SEED))
    if task == "regression":
        wanted = targets[:, None].astype(np.float64)
        base = wanted.mean(axis=0)
    elif targets.max() == 1:
        wanted = targets[:, None]
        base = np.log(wanted.mean(axis=0) / (1 - wanted.mean(axis=0)))
    else:
        wanted = np.eye(int(targets.max()) + 1)[targets]
        base = np.log(wanted.mean(axis=0))
    scores = np.tile(base, (len(targets), 1))

    trees = []                  # the arguments of make_tree
    for _ in range(settings["rounds"]):
        gradient, curvature = scores - wanted, np.ones_like(scores)
        if task == "classification":
            gradient, curvature = _slopes(scores, wanted)
        for output in range(len(base)):
            tree, _, visits = windows.grow(gradient[:, [output]])
            change = settings["learning_rate"] * _fit_leaves(visits, gradient[:, [output]], curvature[:, [output]])
            scores[:, [output]] += visits @ change
            trees.append(tree_from_bins(tree, change, windows.edges, windows.inputs)
                         | {"output": output if len(base) > 1 else None})
    return whole_number_model("shared_boosting", task, table.shape, trees, base, windows.positions, windows.step)


def train_compressed(table: Table, settings: dict) -> TreeModel:
    """A round grows one tree for all classes, and similar leaves share their scores. For three or more classes."""
    targets, rng = table.targets, np.random.default_rng(SEED)
    windows = _Windows(table, settings, rng)
    is_class = np.eye(int(targets.max()) + 1, dtype=np.float32)[targets]
    scores = np.tile(np.log(is_class.mean(axis=0)), (len(targets), 1))

    trees, leaves_of_rows = [], []      # (scikit-learn tree, leaf scores); the leaf of every row at every position
    for _ in range(settings["rounds"]):
        gradient, curvature = _slopes(scores, is_class)
        tree, leaf, visits = windows.grow(gradient)
        if trees and tree.node_count == 1:      # nothing left to learn
            break
        change = settings["learning_rate"] * _fit_leaves(visits, gradient, curvature)
        change -= change.mean(axis=1, keepdims=True)        # the same amount for every class changes nothing
        whole, step = round_scores(change, visits.sum(axis=0))
        scores += visits @ (whole * 2.0**step)
        trees.append((tree, whole * 2.0**step))
        leaves_of_rows.append(leaf)

    grouped, base, shift = group_leaves([change for _, change in trees], leaves_of_rows, targets, rng)
    return TreeModel(
        type="shared_compressed_classification",
        task="classification",
        shape=table.shape,
        trees=tuple(make_tree(**tree_from_bins(tree, change, windows.edges, windows.inputs))
                    for (tree, _), change in zip(trees, grouped)),
        base=round_half_away(base * 2.0**shift).astype(np.int32),
        shift=shift,
        positions=windows.positions,
        step=windows.step,
    )


def _slopes(scores: np.ndarray, is_class: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The gradient and the curvature of the classification loss."""
    chance = probabilities(scores)
    return chance - is_class, np.maximum(chance * (1 - chance), 1e-6)


def _bin_frames(features: np.ndarray, shape: tuple[int, int, int], rng: np.random.Generator) -> tuple[list, np.ndarray]:
    """Like bin_features, but a value has the same thresholds in every frame, because the trees run at all of them."""
    signals, frames, values = shape
    by_frame = features.reshape(-1, *shape).swapaxes(1, 2)
    cells = by_frame.reshape(-1, signals * values)
    edges, bins = bin_features(cells, rng.choice(len(cells), min(len(cells), VIEWS), replace=False))
    edges_of_inputs = [edge for signal in range(signals) for edge in edges[signal * values:][:values] * frames]
    return edges_of_inputs, bins.reshape(by_frame.shape).swapaxes(1, 2).reshape(features.shape)


def _fit_leaves(visits: np.ndarray, gradient: np.ndarray, curvature: np.ndarray) -> np.ndarray:
    """[leaves, scores]: the best change of all leaves together, because one row can reach several of them."""
    changes = []
    for slope, bend in zip(gradient.T, curvature.T):
        total_bend = visits.T @ (visits * bend[:, None]) + L2 * np.eye(visits.shape[1])
        changes.append(np.linalg.solve(total_bend, -visits.T @ slope))
    return np.stack(changes, axis=1)
