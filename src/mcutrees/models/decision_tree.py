"""One tree, from scikit-learn."""

import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..features.timeseries import Table
from .tree_model import SEED, TreeModel, make_tree, round_half_away, task_of, whole_number_model


def train(table: Table, settings: dict) -> TreeModel:
    task = task_of(table.targets)
    options = {"max_depth": settings["depth"], "min_samples_leaf": settings["min_rows_per_leaf"], "random_state": SEED}
    if task == "classification":
        tree = DecisionTreeClassifier(**options).fit(table.features, table.targets).tree_
        shares = tree.value[:, 0, :] / tree.value[:, 0, :].sum(axis=1, keepdims=True)
        value = round_half_away(shares * 255)       # the share of each class in the leaf, in one byte
        whole = make_tree(tree.feature, tree.threshold, tree.children_left, tree.children_right, value)
        return TreeModel("decision_tree", task, table.shape, (whole,), np.zeros(value.shape[1], np.int32))

    tree = DecisionTreeRegressor(**options).fit(table.features, table.targets).tree_
    mean = np.atleast_1d(table.targets.mean(axis=0, dtype=np.float64))      # the leaves hold the distance to it
    nodes = dict(feature=tree.feature, threshold=tree.threshold, left=tree.children_left, right=tree.children_right,
                 value=tree.value[:, :, 0] - mean)
    return whole_number_model("decision_tree", task, table.shape, [nodes], mean)
