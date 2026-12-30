"""Normal gradient boosting. Each tree corrects the errors of the trees before it.

Classification and regression use scikit-learn's histogram boosting. It has one answer per model, so forecasting has its own
loop, in which every tree has one answer for each step.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

from ...features.timeseries import Table
from ..tree_model import SEED, TreeModel, task_of, whole_number_model

ROWS = 10_000                   # training rows of one forecasting tree, drawn anew for every tree
L2 = 1.0                        # stops a leaf with few uncertain rows from getting a huge score (classification)


def train(table: Table, settings: dict) -> TreeModel:
    task = task_of(table.targets)
    trees, base = _forecast(table, settings) if task == "forecasting" else _boost(table, settings, task)
    return whole_number_model("boosting", task, table.shape, trees, base)


def _boost(table: Table, settings: dict, task: str) -> tuple[list[dict], np.ndarray]:
    booster = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
    model = booster(
        max_iter=settings["rounds"],
        max_depth=settings["depth"],
        max_leaf_nodes=settings["leaves_per_tree"],
        learning_rate=settings["learning_rate"],
        min_samples_leaf=settings["min_rows_per_leaf"],
        l2_regularization=L2 if task == "classification" else 0.0,
        early_stopping=False,
        random_state=SEED,
    ).fit(table.features, table.targets)
    base = np.array(model._baseline_prediction, dtype=np.float64).reshape(-1)
    trees = []
    for trees_of_round in model._predictors:        # one tree per class, or one if there are two classes
        for output, tree in enumerate(trees_of_round):
            nodes = tree.nodes
            left = np.where(nodes["is_leaf"] == 1, -1, nodes["left"].astype(np.int64))
            trees.append(dict(feature=nodes["feature_idx"], threshold=nodes["num_threshold"], left=left, right=nodes["right"],
                              value=nodes["value"][:, None], output=output if len(base) > 1 else None))
    return trees, base


def _forecast(table: Table, settings: dict) -> tuple[list[dict], np.ndarray]:
    rng = np.random.default_rng(SEED)
    base = table.targets.mean(axis=0, dtype=np.float64)
    errors = table.targets - base
    trees = []
    for number in range(settings["rounds"]):
        rows = rng.choice(len(errors), ROWS, replace=False) if len(errors) > ROWS else slice(None)
        model = DecisionTreeRegressor(
            max_depth=settings["depth"],
            max_leaf_nodes=settings["leaves_per_tree"],
            min_samples_leaf=settings["min_rows_per_leaf"],
            random_state=SEED + number,
        ).fit(table.features[rows], errors[rows])
        errors -= settings["learning_rate"] * model.predict(table.features).reshape(errors.shape)
        tree = model.tree_
        trees.append(dict(feature=tree.feature, threshold=tree.threshold, left=tree.children_left, right=tree.children_right,
                          value=settings["learning_rate"] * tree.value[:, :, 0]))
    return trees, base
