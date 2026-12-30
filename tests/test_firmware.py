"""user_input_config.h and test_vector.c, next to the model."""

import re
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mcutrees.features.timeseries import PRESETS, Forecast, RawWindow, build_tables
from mcutrees.firmware import FILES, write_firmware
from mcutrees.firmware.feature_config import make_feature_config
from mcutrees.firmware.model_code import returns_class
from mcutrees.models import decision_tree
from mcutrees.models.boosting import compressed, shared, standard
from mcutrees.models.tree_model import TreeModel, make_tree
from mcutrees.preprocessing.data_loader import Dataset, Recording
from test_model_code import build_file, call, call_class
from test_training import SETTINGS

FFT_PRESET = "Generic_32Input_FFTBIN_4Feature_8Frame"
WINDOW = RawWindow(16, 0.5)


# user_input_config.h: the lines of the SDK's own examples, without SKIP_NORMALIZE and OUTPUT_INT

MOTOR_FAULT = """
FE_FFT, FE_DC_REM, FE_BIN, FE_LOG, FE_CONCAT, FE_VARIABLES 3, FE_FRAME_SIZE 256, FE_HL 1, FE_FEATURE_SIZE_PER_FRAME 16,
FE_STACKING_CHANNELS 3, FE_STACKING_FRAME_WIDTH 128, FE_NN_OUT_SIZE 6, FE_OFFSET 0, FE_SCALE 1, FE_FFT_STAGES 8,
FE_MIN_FFT_BIN 1, FE_FFT_BIN_SIZE 8, FE_BIN_NORMALIZE 1, FE_LOG_MUL 20, FE_LOG_BASE 10, FE_LOG_TOL 1e-100, FE_NUM_FRAME_CONCAT 8
"""
ARC_FAULT = """
FE_WIN, FE_FFT, FE_NORMALIZE, FE_BIN, FE_LOG, FE_CONCAT, FE_VARIABLES 1, FE_FRAME_SIZE 1024, FE_HL 1,
FE_FEATURE_SIZE_PER_FRAME 256, FE_STACKING_CHANNELS 1, FE_STACKING_FRAME_WIDTH 256, FE_NN_OUT_SIZE 2, FE_OFFSET 0, FE_SCALE 1,
FE_FFT_STAGES 10, FE_MIN_FFT_BIN 1, FE_FFT_BIN_SIZE 2, FE_BIN_NORMALIZE 0, FE_LOG_MUL 10, FE_LOG_BASE 2.71828183,
FE_LOG_TOL 1e-12, FE_NUM_FRAME_CONCAT 1
"""
JERK_DETECTION = """
FE_RAW, FE_CONCAT, FE_VARIABLES 3, FE_FRAME_SIZE 128, FE_HL 1, FE_FEATURE_SIZE_PER_FRAME 128, FE_STACKING_CHANNELS 3,
FE_STACKING_FRAME_WIDTH 128, FE_NN_OUT_SIZE 2, FE_OFFSET 0, FE_SCALE 1, FE_NUM_FRAME_CONCAT 1
"""
TORQUE_MEASUREMENT = """
FE_VARIABLES 10, FE_FRAME_SIZE 128, FE_HL 1, FE_FEATURE_SIZE_PER_FRAME 128, FE_STACKING_CHANNELS 10,
FE_STACKING_FRAME_WIDTH 128, FE_NN_OUT_SIZE 1
"""


def config_lines(features, signals, classes=(), scores=1):
    model = SimpleNamespace(shape=(signals, 1, 1), base=[0] * scores)
    text = make_feature_config(model, classes, SimpleNamespace(name="motor", features=features))
    return [" ".join(line.split()) for line in re.findall(r"#define (?!INPUT_CONFIG_H_)(.*)", text)]


@pytest.mark.parametrize("features, signals, classes, expected", [
    ("Generic_256Input_FFTBIN_16Feature_8Frame", 3, "abcdef", MOTOR_FAULT),
    ("FFT1024Input_256Feature_1Frame_Full_Bandwidth", 1, "ab", ARC_FAULT),
    ("Generic_128Input_RAW_128Feature_1Frame", 3, "ab", JERK_DETECTION),
    (RawWindow(128), 10, "", TORQUE_MEASUREMENT),
])
def test_config_is_the_same_as_in_the_sdk_examples(features, signals, classes, expected):
    assert config_lines(features, signals, tuple(classes)) == " ".join(expected.split()).split(", ")


@pytest.mark.parametrize("preset", PRESETS)
def test_config_gives_the_values_of_the_preset(preset):
    settings = PRESETS[preset]
    lines = config_lines(preset, 2, ("off", "on"))
    assert f"FE_FRAME_SIZE {settings['frame_size']}" in lines
    assert f"FE_STACKING_FRAME_WIDTH {settings['feature_size_per_frame'] * settings['num_frame_concat']}" in lines
    if "FFT_FE" in settings["transforms"]:
        assert f"FE_MIN_FFT_BIN {settings['min_bin']}" in lines


# test_vector.c

def make_dataset(task):
    """Two signals in every recording, and a short first one that gives no rows."""
    rng = np.random.default_rng(5)
    classes = ("off", "slow", "fast") if task == "classification" else ()
    splits = {}
    for split in ("train", "val", "test"):
        labels = range(len(classes)) if classes else (None, None)
        recordings = [Recording("short.csv", labels[0], np.ones((5, 2)))]
        for label in labels:
            time = np.arange(1500)
            wave = np.sin(time * (0.3 + 0.7 * (label or 0))) * 3
            samples = np.column_stack([wave, wave * 0.5 + 100]) + rng.normal(0, 1, (len(time), 2))
            recordings.append(Recording(f"{label}/{split}.csv", label, samples))
        splits[split] = recordings
    return Dataset(classes, 2, splits)


def write(folder, train, task, features):
    dataset = make_dataset(task)
    tables = build_tables(dataset, task, features, Forecast(1, 2) if task == "forecasting" else None)
    model = train(tables["train"], SETTINGS)
    if task == "forecasting":
        model = replace(model, newest=15)
    write_firmware(folder, model, tables, dataset, SimpleNamespace(name="motor", features=features))
    return model, tables


def read_sets(folder):
    """The arrays of every set, and the split and row they come from."""
    text = (folder / "test_vector.c").read_text(encoding="utf-8")
    sets = []
    for part in re.split(r"// SET \d", text)[1:]:
        arrays = re.findall(r"const float (\w+)\[(\d+)\] = \{(.*?)\};", part, re.DOTALL)
        values = {name: np.array(cells.replace(",", " ").split(), np.float32) for name, _, cells in arrays}
        assert [len(values[name]) for name, _, _ in arrays] == [int(size) for _, size, _ in arrays]
        split, row = re.search(r"(train|val|test) row (\d+)", part).groups()
        sets.append(SimpleNamespace(**values, split=split, row=int(row)))
    return sets


CASES = [
    (decision_tree.train, "classification", FFT_PRESET), (standard.train, "classification", FFT_PRESET),
    (compressed.train, "classification", WINDOW), (shared.train, "classification", FFT_PRESET),
    (standard.train, "regression", WINDOW), (standard.train, "forecasting", WINDOW),
]


@pytest.mark.parametrize("train, task, features", CASES)
def test_golden_output_is_what_the_c_code_gives(train, task, features, tmp_path):
    model, _ = write(tmp_path, train, task, features)
    code, sets = build_file(tmp_path), read_sets(tmp_path)
    assert len(sets) == 4
    for given in sets:
        if returns_class(model):
            assert call_class(code.predict, [given.model_test_input]) == given.golden_output.tolist()
            continue
        output = call(code.predict, len(given.golden_output), [given.model_test_input])
        np.testing.assert_array_equal(output[0], given.golden_output)


@pytest.mark.parametrize("train, task, features", CASES)
def test_raw_samples_give_the_newest_features(train, task, features, tmp_path):
    model, tables = write(tmp_path, train, task, features)
    signals, frames, values = model.shape
    for given in read_sets(tmp_path):
        np.testing.assert_array_equal(given.model_test_input, tables[given.split].features[given.row])
        if features == WINDOW:
            np.testing.assert_array_equal(given.raw_input_test, given.model_test_input)
            continue
        frame = given.raw_input_test.reshape(signals, 32).T
        repeated = Recording("frame.csv", 0, np.tile(frame, (8, 1)).astype(float))
        again = build_tables(Dataset(("off",), 2, {"train": [repeated]}), task, features, None)["train"].features
        newest = given.model_test_input.reshape(model.shape)[:, -1]
        np.testing.assert_allclose(again.reshape(model.shape)[:, -1], newest, rtol=1e-4)


def test_only_the_first_set_is_active(tmp_path):
    write(tmp_path, decision_tree.train, "classification", WINDOW)
    text = re.sub(r"//.*", "", (tmp_path / "test_vector.c").read_text(encoding="utf-8"))
    active = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    assert re.findall(r"const float (\w+)", active) == ["raw_input_test", "model_test_input", "golden_output"]


def test_the_last_three_sets_are_different_classes_of_the_test_split(tmp_path):
    _, tables = write(tmp_path, standard.train, "classification", FFT_PRESET)
    sets = read_sets(tmp_path)[1:]
    assert {given.split for given in sets} == {"test"}
    assert sorted(tables["test"].targets[[given.row for given in sets]]) == [0, 1, 2]


@pytest.mark.parametrize("train, share", [(decision_tree.train, 0.6), (standard.train, 0.1)])
def test_the_first_set_needs_the_most_questions(train, share, tmp_path):
    model, tables = write(tmp_path, train, "classification", FFT_PRESET)
    first = read_sets(tmp_path)[0]
    counts = [questions(model, row) for table in tables.values() for row in table.features]
    assert questions(model, tables[first.split].features[first.row]) == max(counts)
    assert np.mean(np.equal(counts, max(counts))) < share


def questions(model, row):
    """Counted one by one."""
    count = 0
    for tree in model.trees:
        node = 0
        while tree.feature[node] >= 0:
            node = (tree.right if row[tree.feature[node]] > tree.threshold[node] else tree.left)[node]
            count += 1
    return count


def test_shared_trees_get_four_different_test_rows(tmp_path):
    write(tmp_path, shared.train, "classification", FFT_PRESET)
    sets = read_sets(tmp_path)
    assert {given.split for given in sets} == {"test"} and len({given.row for given in sets}) == 4
    assert "most questions" not in (tmp_path / "test_vector.c").read_text(encoding="utf-8")


def test_rows_close_to_a_threshold_are_not_used(tmp_path):
    """One question, "above 0?", and all rows but one are very close to 0."""
    tree = make_tree([0, -2, -2], [0, 0, 0], [1, -1, -1], [2, -1, -1], [[0], [1], [2]])
    model = TreeModel("decision_tree", "regression", (1, 1, 1), (tree,), np.zeros(1, np.int32))
    samples = np.full((60, 2), 1e-6)
    samples[37] = 5
    dataset = Dataset((), 2, {split: [Recording("one.csv", None, samples)] for split in ("train", "val", "test")})
    features = RawWindow(1)
    write_firmware(tmp_path, model, build_tables(dataset, "regression", features, None), dataset,
                   SimpleNamespace(name="motor", features=features))
    sets = read_sets(tmp_path)
    assert sets[0].row == sets[1].row == 37


def test_a_single_test_row_is_enough(tmp_path):
    dataset = make_dataset("regression")
    dataset.splits["test"][:] = [Recording("one.csv", None, np.ones((16, 2)))]
    tables = build_tables(dataset, "regression", WINDOW, None)
    write_firmware(tmp_path, decision_tree.train(tables["train"], SETTINGS), tables, dataset,
                   SimpleNamespace(name="motor", features=WINDOW))
    assert [(given.split, given.row) for given in read_sets(tmp_path)[1:]] == [("test", 0)] * 3


def test_same_files_in_every_run(tmp_path):
    texts = []
    for _ in range(2):
        write(tmp_path, standard.train, "classification", WINDOW)
        texts.append([(tmp_path / name).read_text(encoding="utf-8") for name in FILES])
    assert texts[0] == texts[1]
