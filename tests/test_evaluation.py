from types import SimpleNamespace

import numpy as np
import pytest

from mcutrees.features.timeseries import Table
from mcutrees.training.evaluation import make_report, score


def report(task, targets, answers, features=None, train_targets=(), classes=(), newest=None):
    features = np.zeros((len(targets), 1)) if features is None else np.array(features)
    tables = {
        "train": Table(np.zeros((len(train_targets), 1)), np.array(train_targets), (1, 1, 1)),
        "test": Table(features, np.array(targets), (1, features.shape[1], 1)),
    }
    model = SimpleNamespace(task=task, newest=newest, predict=lambda features: np.array(answers))
    return make_report(model, tables, classes, "motor")


@pytest.mark.parametrize("metric, targets, answers, expected", [
    ("accuracy", [0, 0, 1, 1], [0, 0, 0, 1], 0.75),
    ("f1_macro", [0, 0, 1, 1], [0, 0, 0, 1], (0.8 + 2 / 3) / 2),
    ("f1_macro", [0, 0], [0, 0], 1.0),
    ("rmse", [0.0, 0.0], [3.0, 4.0], 12.5**0.5),
    ("mae", [0.0, 0.0], [3.0, -4.0], 3.5),
    ("smape", [1.0, 0.0], [3.0, 0.0], 50.0),
])
def test_scores(metric, targets, answers, expected):
    assert score(metric, np.array(targets), np.array(answers)) == pytest.approx(expected)


def test_classification_report():
    assert report("classification", [0, 0, 1, 1], [0, 0, 0, 1], classes=("normal", "fault")) == """\
# Test report: motor

| Metric     | Score |
| ---------- | ----- |
| Accuracy   | 0.750 |
| F1 (macro) | 0.733 |

## Scores per class

| Class  | Precision | Recall | F1    |
| ------ | --------- | ------ | ----- |
| normal | 0.667     | 1.000  | 0.800 |
| fault  | 1.000     | 0.500  | 0.667 |

## Confusion matrix

| True class \\ answer | normal | fault |
| ------------------- | ------ | ----- |
| normal              | 2      | 0     |
| fault               | 1      | 1     |
"""


def test_regression_report_compares_with_the_training_mean():
    assert report("regression", [1.0, 3.0], [1.5, 3.5], train_targets=[0.0, 8.0]) == """\
# Test report: motor

| Metric | Model | Training mean |
| ------ | ----- | ------------- |
| RMSE   | 0.5   | 2.236         |
| MAE    | 0.5   | 2             |
"""


def test_forecasting_report_compares_with_the_last_value():
    text = report("forecasting", [[2.0, 3.0]], [[2.0, 4.0]], features=[[9.0, 1.0]], newest=1)
    assert text.splitlines()[2:] == [
        "| Metric    | Model  | Last value |",
        "| --------- | ------ | ---------- |",
        "| RMSE      | 0.7071 | 1.581      |",
        "| MAE       | 0.5    | 1.5        |",
        "| SMAPE (%) | 14.29  | 83.33      |",
    ]
