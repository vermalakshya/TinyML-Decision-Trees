"""The C code answers exactly the same as the model in Python."""

import ctypes
import os
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from mcutrees import UserError
from mcutrees.features.timeseries import RawWindow, Table
from mcutrees.firmware.model_code import (
    LEFT_IS_LEAF, NEVER_RIGHT, RIGHT_IS_LEAF, make_decision_tree_tables, make_model_code, make_shared_tables,
    make_tables, returns_class,
)
from mcutrees.models import decision_tree
from mcutrees.models.boosting import compressed, shared, standard
from mcutrees.models.tree_model import FrameView, TreeModel, make_tree
from test_training import SETTINGS, make_table


def find_compiler():
    """gcc or clang for the same word size as this Python. MinGW is often 32-bit."""
    for name in ("gcc", "clang"):
        if path := shutil.which(name):
            macros = subprocess.run([path, "-dM", "-E", "-x", "c", "-"], input="", capture_output=True, text=True).stdout
            if f"__SIZEOF_POINTER__ {ctypes.sizeof(ctypes.c_void_p)}\n" in macros:
                return path
    return None


COMPILER = find_compiler()
NO_COMPILER = "needs gcc or clang for the same word size as Python"
STRICT = ["-std=c99", "-Wall", "-Wextra", "-Wconversion", "-Werror", "-pedantic", *([] if os.name == "nt" else ["-fPIC"])]
EXTREMES = np.float32([-np.inf, np.inf, -0.0, 0.0, 1e-45, -1e-45, 3.4e38, -3.4e38])


def write(folder, model, features=RawWindow(8)):
    classes = tuple(f"class {number}" for number in range(max(len(model.base), 2))) if model.task == "classification" else ()
    header, code = make_model_code(model, classes, SimpleNamespace(name="motor", features=features))
    (folder / "model.h").write_text(header, encoding="utf-8")
    (folder / "model.c").write_text(code, encoding="utf-8")
    return max(len(model.base), len(classes))


def build(folder, model, features=RawWindow(8), options=("-O2",)):
    """The C functions of a model, and the number of outputs."""
    outputs = write(folder, model, features)
    return build_file(folder, options), outputs


def build_file(folder, options=("-O2",)):
    """The C functions of the model.c in a folder."""
    if COMPILER is None:
        pytest.skip(NO_COMPILER)
    subprocess.run([COMPILER, *STRICT, *options, "-c", folder / "model.c", "-o", folder / "model.o"], check=True)
    subprocess.run([COMPILER, "-shared", folder / "model.o", "-o", folder / "model.so"], check=True)
    return ctypes.CDLL(str(folder / "model.so"))


def call(function, outputs, rows):
    """The output for every row."""
    rows = np.ascontiguousarray(rows, np.float32)
    answers = np.full((len(rows), outputs), np.nan, np.float32)
    function.restype = None
    for row, answer in zip(rows, answers):
        function(row.ctypes.data_as(ctypes.c_void_p), answer.ctypes.data_as(ctypes.c_void_p))
    return answers


def call_class(function, rows):
    """The class that a decision tree returns for every row."""
    function.restype = ctypes.c_int
    return [function(row.ctypes.data_as(ctypes.c_void_p)) for row in np.ascontiguousarray(rows, np.float32)]


def assert_same(folder, model, rows, options=("-O2",)):
    code, outputs = build(folder, model, options=options)
    if returns_class(model):
        np.testing.assert_array_equal(call_class(code.predict, rows), model.predict(rows))
        return
    output, expected = call(code.predict, outputs, rows), model.predict(rows)
    if model.task != "classification":
        np.testing.assert_array_equal(output, expected.reshape(output.shape))
        return
    np.testing.assert_array_equal(output.argmax(axis=1), expected)
    scores = model.scores(rows)
    np.testing.assert_array_equal(output[:, -scores.shape[1]:] * 2.0**model.shift, scores)


def near_thresholds(model, features):
    """Rows with extreme values, and for normal trees with values exactly on a threshold, right above and right below it."""
    rng = np.random.default_rng(3)
    rows = features.copy()
    for tree in () if model.view else model.trees:
        for node in np.flatnonzero(tree.feature >= 0):
            threshold = tree.threshold[node]
            values = [threshold, *np.nextafter(threshold, np.float32([-np.inf, np.inf]))]
            rows[rng.integers(0, len(rows), 60), tree.feature[node]] = rng.choice(values, 60)
    extreme = rng.random(rows.shape) < 0.02
    rows[extreme] = rng.choice(EXTREMES, extreme.sum())
    return rows


MODELS = [
    (decision_tree.train, "classification", 2), (decision_tree.train, "classification", 3),
    (decision_tree.train, "regression", 3), (decision_tree.train, "forecasting", 3),
    (standard.train, "classification", 2), (standard.train, "classification", 3),
    (standard.train, "regression", 3), (standard.train, "forecasting", 3),
    (compressed.train, "classification", 3), (shared.train, "classification", 2), (shared.train, "classification", 3),
]


@pytest.mark.parametrize("options", [("-O2",), ("-O3", "-ffast-math")], ids=["O2", "fast-math"])
@pytest.mark.parametrize("train, task, classes", MODELS)
def test_same_answers_as_python(train, task, classes, options, tmp_path):
    table = make_table(task, classes)
    model = train(table, SETTINGS)
    assert_same(tmp_path, model, np.concatenate([table.features, near_thresholds(model, table.features)]), options)


@pytest.mark.parametrize("train", [decision_tree.train, standard.train])
def test_forecast_starts_at_the_newest_sample(train, tmp_path):
    table = make_table("forecasting")
    model = train(table, SETTINGS)
    model = TreeModel(**{**vars(model), "newest": 7})
    assert_same(tmp_path, model, table.features)


@pytest.mark.parametrize("options", [("-O2",), ("-O3", "-ffast-math")], ids=["O2", "fast-math"])
@pytest.mark.parametrize("train", [standard.train, shared.train])
def test_silent_signal_answers_the_same_on_the_chip(train, options, tmp_path):
    """The log of 0 is -2000 in Python and minus infinity in the SDK."""
    table = make_table("classification")
    silent = np.random.default_rng(2).random(table.features.shape) < 0.05
    table.features[silent] = -2000
    model = train(table, SETTINGS)
    code, outputs = build(tmp_path, model, "Generic_256Input_FFTBIN_16Feature_8Frame", options)
    on_chip = np.where(silent, np.float32(-np.inf), table.features)
    np.testing.assert_array_equal(call(code.predict, outputs, on_chip), call(code.predict, outputs, table.features))
    np.testing.assert_array_equal(call(code.predict, outputs, on_chip).argmax(axis=1), model.predict(table.features))


def shared_table(signals, frames, values, classes=3, rows=300):
    """Whole numbers, so that many differences are exactly on a threshold. The second value is far larger than the others."""
    rng = np.random.default_rng(4)
    label = np.arange(rows) % classes
    features = rng.integers(-9, 10, (rows, signals, frames, values)).astype(np.float32)
    features[:, 0, frames // 2] += 5 * label[:, None]
    features[..., 1:2] = 40_000 + 1000 * features[..., 1:2]
    return Table(features.reshape(rows, -1), label, (signals, frames, values))


SHARED = {
    "one value per frame": ((2, 32, 1), {"frames_per_tree": 7}),
    "differences only": ((2, 32, 1), {"frames_per_tree": 7, "differences_only": True}),
    "a scale per value": ((2, 6, 5), {"frames_per_tree": 1}),
    "every second frame": ((2, 300, 1), {"frames_per_tree": 200}),
    "254 numbers": ((2, 3, 127), {"frames_per_tree": 1}),
    "too many numbers for a byte": ((3, 3, 100), {"frames_per_tree": 1}),
    "one position": ((2, 4, 3), {"frames_per_tree": 4}),
    "deep trees": ((2, 8, 3), {"depth": 7, "min_rows_per_leaf": 1}),
}


@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("shape, settings", SHARED.values(), ids=SHARED)
def test_shared_trees_of_every_shape(shape, settings, classes, tmp_path):
    table = shared_table(*shape, classes)
    model = shared.train(table, SETTINGS | {"rounds": 6} | settings)
    assert model.questions > 0
    assert_same(tmp_path, model, np.concatenate([table.features, near_thresholds(model, table.features)]))


def leaf_only(value, output=None):
    return make_tree([-1], [0.0], [-1], [-1], np.array([value]), output)


def small_tree():
    """Question 0: right is a leaf. Question 1, on its left: no leaves. Questions 2 and 3, below it: two leaves each."""
    return make_tree(
        feature=[5, 6, -1, 7, 8, -1, -1, -1, -1], threshold=[1.0, -1.0, 0, 0.0, 2.0, 0, 0, 0, 0],
        left=[1, 3, -1, 5, 7, -1, -1, -1, -1], right=[2, 4, -1, 6, 8, -1, -1, -1, -1],
        value=np.array([[0], [0], [10], [0], [0], [20], [30], [40], [50]]),
    )


def test_tables_of_a_small_tree():
    model = TreeModel("boosting", "regression", (1, 9, 1), (small_tree(), leaf_only([7]), small_tree()), np.int32([1]))
    tables = make_tables(model)
    one, minus_one, two = 0x3F800000, 0xBF800000 - 2**32, 0x40000000
    assert tables.questions[:4] == [
        (one, 5 * 4 + RIGHT_IS_LEAF, 0),
        (minus_one ^ 0x7FFFFFFF, 6 * 4, 2),
        (0, 7 * 4 + LEFT_IS_LEAF + RIGHT_IS_LEAF, 1),
        (two, 8 * 4 + LEFT_IS_LEAF + RIGHT_IS_LEAF, 3),
    ]
    assert tables.leaves[:5] == [[10], [20], [30], [40], [50]]
    assert tables.roots == [0, 4]
    assert tables.base == [8]       # the tree without a question always adds 7


@pytest.mark.parametrize("task, trees, base", [
    ("regression", [leaf_only([7])], [1]),
    ("classification", [leaf_only([7], output=1)], [1, 2, 3]),
    ("classification", [leaf_only([5])], [-9]),
    ("forecasting", [leaf_only([1, 2])], [3, 4]),
])
def test_model_without_questions(task, trees, base, tmp_path):
    model = TreeModel("boosting", task, (1, 8, 1), tuple(trees), np.int32(base), newest=7 if task == "forecasting" else None)
    assert_same(tmp_path, model, np.arange(16, dtype=np.float32).reshape(2, 8))


def test_shared_model_without_questions(tmp_path):
    model = shared.train(shared_table(2, 8, 1), SETTINGS | {"min_rows_per_leaf": 10**6})
    assert model.questions == 0
    assert_same(tmp_path, model, shared_table(2, 8, 1).features)


def test_shared_trees_are_filled_up():
    """A tree with a leaf on the right of the first question, and one more question on the left."""
    tree = make_tree([1, 0, -1, -1, -1], [5, -3, 0, 0, 0], [1, 3, -1, -1, -1], [2, 4, -1, -1, -1],
                     np.array([[0], [0], [12], [-4], [8]]))
    view = FrameView((1, 4, 1), frames=2, step=1, spacing=1, scale=np.float32([1]), centre=np.int32([0]),
                     questions=np.int32([[1, -1], [1, 0]]))
    trees = tree, leaf_only([5])
    tables = make_shared_tables(TreeModel("shared_boosting", "classification", (1, 4, 1), trees, np.int32([1]), view=view))
    assert tables.questions == [(5, 1, 0), (-3, 1, 2), (NEVER_RIGHT, 0, 0)]     # number 2 is always 0
    assert (tables.leaves, tables.shifts) == ([-1, 2, 3, 3], [2])
    assert tables.base == [16]      # the tree without a question adds 5 at each of the 3 positions


def test_equal_leaves_are_stored_once():
    leaves = np.array([[0, 0, 0], [1, 2, 3], [4, 5, 6]])
    tree = make_tree([0, -1, -1], [1.0, 0, 0], [1, -1, -1], [2, -1, -1], leaves)
    tables = make_tables(TreeModel("compressed_boosting", "classification", (1, 8, 1), (tree,) * 9, np.int32([0, 0, 0])))
    assert tables.patterns == [[1, 2, 3], [4, 5, 6]]
    assert tables.leaves == [0, 1] * 9


def class_tree(feature, threshold, left, right, value):
    tree = make_tree(feature, threshold, left, right, np.array(value))
    return TreeModel("decision_tree", "classification", (1, 8, 1), (tree,), np.zeros(tree.value.shape[1], np.int32))


def test_rows_of_a_decision_tree(tmp_path):
    """A question with a leaf on the right, one without a leaf, and two with leaves on both sides."""
    tree = small_tree()
    model = TreeModel("decision_tree", "regression", (1, 9, 1), (tree,), np.int32([-5]), shift=3)
    tables = make_decision_tree_tables(model)
    assert tables.nodes == [
        ("1.0f", 5 * 4 + RIGHT_IS_LEAF, 0), ("-1.0f", 6 * 4, 2),
        ("0.0f", 7 * 4 + LEFT_IS_LEAF + RIGHT_IS_LEAF, 1), ("2.0f", 8 * 4 + LEFT_IS_LEAF + RIGHT_IS_LEAF, 3),
    ]
    assert tables.leaves == [[10], [20], [30], [40], [50]]
    rows = np.random.default_rng(6).normal(0, 2, (200, 9)).astype(np.float32)
    assert_same(tmp_path, model, near_thresholds(model, rows))


@pytest.mark.parametrize("task, value, base", [
    ("classification", [0, 255], [0, 0]), ("regression", [7], [-1]), ("forecasting", [1, 2], [3, 4]),
])
def test_decision_tree_with_a_constant_answer(task, value, base, tmp_path):
    model = TreeModel("decision_tree", task, (1, 8, 1), (leaf_only(value),), np.int32(base), shift=2)
    assert_same(tmp_path, model, np.arange(16, dtype=np.float32).reshape(2, 8))


def test_threshold_text_is_the_same_float():
    values = np.random.default_rng(7).integers(0, 0x7F800000, 5000).astype(np.uint32).view(np.float32)
    for value in [*values, *-values, *np.float32([0, 5, 1e-45, 3.4028235e38, 16777216])]:
        model = class_tree([0, -1, -1], [value, 0, 0], [1, -1, -1], [2, -1, -1], [[0, 0], [1, 0], [0, 1]])
        text = make_decision_tree_tables(model).nodes[0][0]
        assert re.fullmatch(r"-?\d+(\.\d+)?(e[+-]\d+)?f", text) and ("." in text or "e" in text)
        assert np.float32(text[:-1]) == value and len(re.sub(r"e.*|\D", "", text).strip("0")) <= 9


def test_model_must_fit():
    with pytest.raises(UserError, match="more than 16384 inputs"):
        make_tables(TreeModel("boosting", "regression", (1, 20_000, 1), (small_tree(),), np.int32([0])))
    with pytest.raises(UserError, match="too large"):
        make_tables(TreeModel("boosting", "regression", (1, 9, 1), (small_tree(),) * 20_000, np.int32([0])))


def test_header_explains_input_and_output():
    model = TreeModel("boosting", "classification", (2, 8, 16), (small_tree(),), np.int32([0]))
    preset = SimpleNamespace(name="motor", features="Generic_256Input_FFTBIN_16Feature_8Frame")
    header = make_model_code(model, ("off", "on"), preset)[0]
    for text in ("#define MODEL_INPUTS   256", "#define MODEL_OUTPUTS  2", "output[1]  on", preset.features, "after 8 frames"):
        assert text in header


def test_header_of_a_decision_tree():
    model = class_tree([0, -1, -1], [1.0, 0, 0], [1, -1, -1], [2, -1, -1], [[0, 0], [1, 0], [0, 1]])
    header = make_model_code(model, ("off", "on"), SimpleNamespace(name="motor", features=RawWindow(8)))[0]
    assert "int predict(const float input[MODEL_INPUTS]);" in header and " *   1  on\n" in header
    assert "output" not in header.lower()
