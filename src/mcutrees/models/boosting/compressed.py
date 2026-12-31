"""Compressed gradient boosting, for three or more classes.

Normal boosting grows one tree per class in every round. Here a round grows one tree, and each leaf has a score for every
class. While training, the scores are rounded to 4 bits, so that later trees correct the rounding. At the end, similar leaves
are put into groups, and all leaves of a group get the same scores. The C code then stores one small table of scores, and only
a row number in each leaf.
"""

import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from ...features.timeseries import Table
from ..tree_model import SEED, TreeModel, make_tree, round_half_away

ROWS = 10_000                   # training rows that choose the questions of one tree, drawn anew for every tree
BINS = 128                      # thresholds tried per feature
GROUPS = 32                     # rows in the table of leaf scores
L2 = 1.0                        # keeps the scores of leaves with few rows small
FOUR_BIT = 7                    # largest 4-bit score
EIGHT_BIT = 127
FINEST_STEP = -12               # the smallest step between two leaf scores is 2**-12


def train(table: Table, settings: dict) -> TreeModel:
    features, targets = table.features, table.targets
    classes = int(targets.max()) + 1
    rng = np.random.default_rng(SEED)
    edges, bins = bin_features(features, _sample(targets, rng))
    is_class = np.eye(classes, dtype=np.float32)[targets]
    base = np.log(is_class.mean(axis=0))
    scores = np.tile(base, (len(targets), 1))

    trees, leaves_of_rows = [], []      # (scikit-learn tree, leaf scores); the leaf of every row
    for _ in range(settings["rounds"]):
        chance = probabilities(scores)
        gradient, curvature = chance - is_class, np.maximum(chance * (1 - chance), 1e-6)
        rows = _sample(targets, rng)
        tree = DecisionTreeRegressor(
            max_depth=settings["depth"],
            max_leaf_nodes=settings["leaves_per_tree"],
            min_samples_leaf=settings["min_rows_per_leaf"],
            max_features=min(features.shape[1], max(16, features.shape[1] // 10)),
            random_state=int(rng.integers(2**31)),
        ).fit(bins[rows], -gradient[rows]).tree_
        if trees and tree.node_count == 1:      # nothing left to learn
            break
        leaf = np.searchsorted(np.flatnonzero(tree.children_left < 0), tree.apply(bins))
        change = -settings["learning_rate"] * _sum_per_leaf(gradient, leaf) / (_sum_per_leaf(curvature, leaf) + L2)
        change -= change.mean(axis=1, keepdims=True)        # the same amount for every class changes nothing
        whole, step = round_scores(change, np.bincount(leaf))
        scores += (whole * 2.0**step)[leaf]
        trees.append((tree, whole * 2.0**step))
        leaves_of_rows.append(leaf)

    grouped, base, shift = group_leaves([change for _, change in trees], leaves_of_rows, targets, rng)
    return TreeModel(
        type="compressed_classification",
        task="classification",
        shape=table.shape,
        trees=tuple(make_tree(**tree_from_bins(tree, change, edges, np.arange(features.shape[1])))
                    for (tree, _), change in zip(trees, grouped)),
        base=round_half_away(base * 2.0**shift).astype(np.int32),
        shift=shift,
    )


def _sample(targets: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """ROWS random rows, and a few more if a class would be missing."""
    if len(targets) <= ROWS:
        return np.arange(len(targets))
    return np.union1d(rng.choice(len(targets), ROWS, replace=False), np.unique(targets, return_index=True)[1])


def _sum_per_leaf(values: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    return np.stack([np.bincount(leaf, column) for column in values.T], axis=1)


# Also used by shared.py

def bin_features(features: np.ndarray, rows: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """The thresholds of every feature, and between which of them each value lies."""
    points = np.linspace(0, 1, BINS + 1)[1:-1]
    edges = [np.unique(np.quantile(column, points).astype(np.float32)) for column in features[rows].T]
    bins = [np.searchsorted(edge, column, side="left") for edge, column in zip(edges, features.T)]
    return edges, np.stack(bins, axis=1).astype(np.float32)


def probabilities(scores: np.ndarray) -> np.ndarray:
    """The chance of every class, or of class 1 if there is one score."""
    if scores.shape[1] == 1:
        return 1 / (1 + np.exp(-scores))
    raised = np.exp(scores - scores.max(axis=1, keepdims=True))
    return raised / raised.sum(axis=1, keepdims=True)


def round_scores(scores: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, int]:
    """4-bit scores, and the power of two that is one step. Takes the step with the smallest total error."""
    coarsest = int(np.ceil(np.log2(max(np.abs(scores).max(), 1e-9) / FOUR_BIT)))
    choices = []
    for step in sorted({max(coarsest - finer, FINEST_STEP) for finer in range(3)}, reverse=True):
        whole = np.clip(np.round(scores / 2.0**step), -FOUR_BIT, FOUR_BIT)
        choices.append((np.sum(weight[:, None] * (scores - whole * 2.0**step)**2), whole, step))
    _, whole, step = min(choices, key=lambda choice: choice[0])
    return whole, step


def group_leaves(changes: list[np.ndarray], leaves_of_rows: list[np.ndarray], targets: np.ndarray,
                 rng: np.random.Generator) -> tuple[list[np.ndarray], np.ndarray, int]:
    """Group similar leaves and fit one row of scores per group. Returns the leaves of every tree, the base and the shift.

    `leaves_of_rows` holds for every tree the leaf of each row, or in shared.py the leaves of each row, one per position.
    """
    every_leaf = np.concatenate(changes)
    rows_in_leaf = np.concatenate([np.bincount(leaf.ravel()) for leaf in leaves_of_rows])
    groups = min(GROUPS, len(np.unique(every_leaf, axis=0)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # scikit-learn's note about memory on Windows
        group = KMeans(groups, n_init=2, random_state=SEED).fit(every_leaf, sample_weight=np.sqrt(rows_in_leaf)).labels_

    group_of_leaf = np.split(group, np.cumsum([len(change) for change in changes])[:-1])
    rows = _sample(targets, rng)
    visits = np.zeros((len(rows), groups))      # how often each row lands in each group
    for groups_of_tree, leaf in zip(group_of_leaf, leaves_of_rows):
        np.add.at(visits, (np.arange(len(rows)), groups_of_tree[leaf[rows]].T), 1)
    scale = 8.0 / visits[0].sum()               # keeps the inputs of the regression near 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # not fully converged is fine, and C has a new name from 1.10
        model = LogisticRegression(C=30.0, max_iter=150).fit(visits * scale, targets[rows])
    scores = (model.coef_ - model.coef_.mean(axis=0)).T * scale
    shift = int(np.floor(np.log2(EIGHT_BIT / max(np.abs(scores).max(), 1e-3))))
    scores = round_half_away(scores * 2.0**shift)
    return [scores[groups_of_tree] for groups_of_tree in group_of_leaf], model.intercept_, shift


def tree_from_bins(tree, leaf_scores: np.ndarray, edges: list[np.ndarray], inputs: np.ndarray) -> dict:
    """The arguments of make_tree for a tree that was trained on bins of `inputs`.

    "bin > b" is the same question as "input > edges[b]".
    """
    leaf = tree.children_left < 0
    feature, threshold = np.full(tree.node_count, -1), np.zeros(tree.node_count)
    feature[~leaf] = inputs[tree.feature[~leaf]]
    threshold[~leaf] = [edges[number][int(b)] for number, b in zip(feature[~leaf], tree.threshold[~leaf])]
    value = np.zeros((tree.node_count, leaf_scores.shape[1]))
    value[leaf] = leaf_scores
    return dict(feature=feature, threshold=threshold, left=tree.children_left, right=tree.children_right, value=value)
