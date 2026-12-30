import json

import numpy as np
import pytest

from mcutrees.models.tree_model import FrameView, Tree, TreeModel, make_tree

NONE = -1


def question(feature, threshold, low, high, output=None):
    """A tree with one question and a leaf on each side."""
    return Tree(
        feature=np.array([feature, NONE, NONE]),
        threshold=np.array([threshold, 0, 0], np.float32),
        left=np.array([1, NONE, NONE]),
        right=np.array([2, NONE, NONE]),
        value=np.array([np.zeros_like(low), low, high]),
        output=output,
    )


def model(*trees, task="classification", base=(0, 0), **fields):
    return TreeModel("boosting", task, (2, 1, 1), trees, np.array(base, np.int32), **fields)


def test_a_question_goes_right_only_above_the_threshold():
    tree = question(1, 5.0, [1, 0], [0, 1])
    assert tree.leaves(np.float32([[9, 4], [9, 5], [0, 5.1]])).tolist() == [1, 1, 2]


def test_scores_add_up_over_all_trees():
    trees = question(0, 0.0, [1, 2], [3, 4]), question(1, 0.0, [10], [20], output=1)
    assert model(*trees, base=(100, 0)).scores(np.float32([[-1, -1], [1, 1]])).tolist() == [[101, 12], [103, 24]]


def test_answers_of_every_task():
    features = np.float32([[-1, 7], [1, 7]])
    assert model(question(0, 0.0, [5, 3], [3, 5])).predict(features).tolist() == [0, 1]
    assert model(question(0, 0.0, [-5], [5]), base=(0,)).predict(features).tolist() == [0, 1]
    assert model(question(0, 0.0, [-3], [3]), task="regression", base=(1,), shift=1).predict(features).tolist() == [-1, 2]
    forecast = model(question(0, 0.0, [-2, 2], [4, 6]), task="forecasting", shift=1, newest=1)
    assert forecast.predict(features).tolist() == [[6, 8], [9, 10]]


def test_shared_trees_run_at_every_position():
    view = FrameView((1, 4, 1), frames=2, step=1, spacing=1, scale=np.float32([1]), centre=np.int32([10]),
                     questions=np.int32([[0, -1], [1, 0]]))
    features = np.float32([[10, 12, 11, 15]])
    assert view.numbers(features).tolist() == [[0, 2], [2, -1], [1, 4]]     # first number, rise to the next one
    shared = TreeModel("shared_boosting", "classification", (1, 4, 1), (question(1, 0.0, [0, 1], [1, 0]),),
                       np.int32([0, 0]), view=view)
    assert shared.scores(features).tolist() == [[2, 1]]


def test_scores_must_fit_in_32_bits():
    with pytest.raises(ValueError):
        model(question(0, 0.0, [2**30], [2**30]), question(0, 0.0, [2**30], [2**30]), base=(0,))


def test_thresholds_give_the_same_answer_in_float32():
    threshold = 0.1     # no float32: the closest one is above it
    tree = make_tree([0, -2, -2], [threshold, 0, 0], [1, -1, -1], [2, -1, -1], np.zeros((3, 1)))
    above = np.float32(0.1)
    below = np.nextafter(above, np.float32(0))
    assert tree.leaves(np.array([[below], [above]])).tolist() == [1, 2]


def test_model_file(tmp_path):
    path = tmp_path / "model.json"
    model(question(1, 0.1, [1, 2], [3, 4])).save(path, {"name": "motor", "classes": ("off", "on")})
    content = json.loads(path.read_text(encoding="utf-8"))
    assert [content[key] for key in ("format", "name", "classes", "type")] == [1, "motor", ["off", "on"], "boosting"]
    assert content["trees"][0]["value"] == [[0, 0], [1, 2], [3, 4]]
    assert "view" not in content
