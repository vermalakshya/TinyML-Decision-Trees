"""Every model type: it learns, survives saving, and calculates the same as scikit-learn."""

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from mcutrees.features.timeseries import Table
from mcutrees.models import decision_tree
from mcutrees.models.boosting import compressed, shared, standard
from mcutrees.models.tree_model import TreeModel

SHAPE = (2, 8, 3)               # signals, frames, values per frame
SETTINGS = {
    "rounds": 15, "depth": 3, "leaves_per_tree": 8, "learning_rate": 0.3, "min_rows_per_leaf": 5,
    "frames_per_tree": 2, "differences_only": False,
}


def make_table(task, classes=3, rows=600):
    """A bump of the size of the class, at a random frame of the second signal."""
    rng = np.random.default_rng(1)
    label = np.arange(rows) % classes
    features = rng.normal(size=(rows, *SHAPE)).astype(np.float32)
    features[np.arange(rows), 1, rng.integers(0, 8, rows), 2] += 6 * label
    features = features.reshape(rows, -1)
    size = features.max(axis=1)
    targets = {"classification": label, "regression": size, "forecasting": np.stack([size, 2 * size], axis=1)}[task]
    return Table(features, targets, SHAPE)


TRAINERS = [
    (decision_tree.train, "classification"), (decision_tree.train, "regression"), (decision_tree.train, "forecasting"),
    (standard.train, "classification"), (standard.train, "regression"), (standard.train, "forecasting"),
    (compressed.train, "classification"), (shared.train, "classification"),
]


@pytest.mark.parametrize("train, task", TRAINERS)
def test_saved_model_answers_the_same(train, task, tmp_path):
    table = make_table(task)
    model = train(table, SETTINGS)
    model.save(tmp_path / "model.json", {})
    loaded = TreeModel.load(tmp_path / "model.json")
    np.testing.assert_array_equal(loaded.scores(table.features), model.scores(table.features))
    np.testing.assert_array_equal(loaded.predict(table.features), model.predict(table.features))
    assert (loaded.type, loaded.task, loaded.questions) == (model.type, task, model.questions)


@pytest.mark.parametrize("train", [standard.train, compressed.train, shared.train])
def test_boosting_learns_the_classes(train):
    table = make_table("classification")
    assert np.mean(train(table, SETTINGS).predict(table.features) == table.targets) > 0.9


def test_boosting_has_no_huge_leaf():
    """A few wrong labels must not lead to a huge score: rounding would then lose the small ones."""
    table = make_table("classification")
    targets = table.targets.copy()
    targets[:6] = (targets[:6] + 1) % 3
    settings = {**SETTINGS, "rounds": 60, "depth": 2, "leaves_per_tree": 4, "min_rows_per_leaf": 1}
    model = standard.train(Table(table.features, targets, SHAPE), settings)
    assert max(np.abs(tree.value).max() for tree in model.trees) / 2**model.shift < 1.5     # 3.0 without L2


@pytest.mark.parametrize("train", [standard.train, shared.train])
def test_two_classes(train):
    table = make_table("classification", classes=2)
    assert np.mean(train(table, SETTINGS).predict(table.features) == table.targets) > 0.9


def test_same_answers_as_scikit_learn():
    tree = {"max_depth": 3, "min_samples_leaf": 5, "random_state": 0}
    boosting = {**tree, "max_iter": 15, "max_leaf_nodes": 8, "learning_rate": 0.3, "early_stopping": False}
    classifier = HistGradientBoostingClassifier(**boosting, l2_regularization=1.0)
    for train, original in [
        (decision_tree.train, DecisionTreeClassifier(**tree)), (standard.train, classifier),
    ]:
        table = make_table("classification")
        expected = original.fit(table.features, table.targets).predict(table.features)
        assert np.mean(train(table, SETTINGS).predict(table.features) == expected) > 0.995      # near ties can differ
    for train, original in [
        (decision_tree.train, DecisionTreeRegressor(**tree)), (standard.train, HistGradientBoostingRegressor(**boosting)),
    ]:
        table = make_table("regression")
        expected = original.fit(table.features, table.targets).predict(table.features)
        np.testing.assert_allclose(train(table, SETTINGS).predict(table.features), expected, atol=0.01)


@pytest.mark.parametrize("train", [decision_tree.train, standard.train])
def test_constant_target_is_always_the_answer(train):
    table = make_table("regression")
    model = train(Table(table.features, np.full(600, 21.5, np.float32), SHAPE), SETTINGS)
    assert set(model.predict(table.features).tolist()) == {21.5}


@pytest.mark.parametrize("train", [standard.train, compressed.train, shared.train])
def test_nothing_to_learn(train):
    """Too few rows for a single question."""
    table = make_table("classification", rows=30)
    settings = {**SETTINGS, "min_rows_per_leaf": 10_000}
    assert train(table, settings).questions == 0


def test_shared_trees_see_old_frames_unchanged():
    """The firmware can keep the scores of earlier positions: one frame later, they only move up by one."""
    samples = np.random.default_rng(2).normal(size=(2, 9, 3)).astype(np.float32)
    view = shared.train(make_table("classification"), SETTINGS).view
    now, later = (view.numbers(samples[:, start:start + 8].reshape(1, -1)) for start in (0, 1))
    np.testing.assert_array_equal(now[1:], later[:-1])


def test_differences_ignore_the_mean_of_the_window():
    rng = np.random.default_rng(3)
    label = np.arange(300) % 3
    samples = rng.normal(size=(300, 2, 32)).cumsum(axis=2) * (1 + label)[:, None, None]
    table = Table(samples.reshape(300, -1).astype(np.float32), label, (2, 32, 1))
    model = shared.train(table, {**SETTINGS, "frames_per_tree": 8, "differences_only": True})
    moved = samples + rng.normal(size=(300, 2, 1))
    number, other = model.view.questions.T
    assert np.array_equal(number // 8, other // 8) and np.all(number != other)      # two samples of one signal
    change = model.view.numbers(moved.reshape(300, -1).astype(np.float32)) - model.view.numbers(table.features)
    assert np.abs(change).max() <= 2        # only the rounding to whole numbers
