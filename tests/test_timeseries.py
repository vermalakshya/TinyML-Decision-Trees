"""tensorlab_reference.npz holds the results of TensorLab 1.4.0's own code for the same samples."""

from pathlib import Path

import numpy as np
import pytest

from mcutrees import UserError
from mcutrees.features.timeseries import PRESETS, Forecast, RawWindow, build_tables
from mcutrees.preprocessing.data_loader import Dataset, Recording

TENSORLAB = np.load(Path(__file__).with_name("tensorlab_reference.npz"))
SAMPLES = TENSORLAB["samples"].astype(float)
WINDOW = RawWindow(frame_size=16, stride_size=0.3)


def dataset(*recordings, classes=()):
    """The same recordings in every split. Each is (label, samples)."""
    members = [Recording(f"{number}.csv", label, samples) for number, (label, samples) in enumerate(recordings)]
    return Dataset(classes, members[0].samples.shape[1], {split: members for split in ("train", "val", "test")})


def train_table(samples, task, features, forecast=None):
    label, classes = (0, ("on",)) if task == "classification" else (None, ())
    return build_tables(dataset((label, samples), classes=classes), task, features, forecast)["train"]


# Same results as TensorLab

@pytest.mark.parametrize("name", PRESETS)
def test_presets(name):
    preset = PRESETS[name]
    samples = SAMPLES[:(preset["num_frame_concat"] + 1) * preset["frame_size"] + 3]
    np.testing.assert_allclose(train_table(samples, "classification", name).features, TENSORLAB[name], rtol=1e-5, atol=1e-4)


def test_raw_windows():
    table = train_table(SAMPLES[:60], "classification", WINDOW)
    np.testing.assert_array_equal(table.features, TENSORLAB["raw_features"])


def test_regression():
    table = train_table(SAMPLES[:60], "regression", WINDOW)
    np.testing.assert_array_equal(table.features, TENSORLAB["regression_features"])
    np.testing.assert_allclose(table.targets[:, None], TENSORLAB["regression_targets"], rtol=1e-6)


def test_forecasting():
    table = train_table(SAMPLES[:60], "forecasting", WINDOW, Forecast(target=1, horizon=3))
    np.testing.assert_array_equal(table.features, TENSORLAB["forecasting_features"])
    np.testing.assert_array_equal(table.targets, TENSORLAB["forecasting_targets"])


# Layout of the table

def test_a_row_holds_one_signal_after_the_other():
    samples = np.array([[1, 10], [2, 20], [3, 30], [4, 40]])
    table = train_table(samples, "classification", RawWindow(2))
    assert table.features.tolist() == [[1, 2, 10, 20], [3, 4, 30, 40]]


@pytest.mark.parametrize("features, shape", [
    ("Generic_256Input_FFTBIN_16Feature_8Frame", (3, 8, 16)),
    ("Generic_512Input_FFT_256Feature_1Frame", (3, 1, 256)),
    ("FFT1024Input_64Feature_4Frame_Half_Bandwidth", (3, 4, 64)),
    ("Generic_128Input_RAW_128Feature_1Frame", (3, 128, 1)),
    (RawWindow(16), (3, 16, 1)),
])
def test_shape(features, shape):
    table = train_table(np.ones((4096, 3)), "classification", features)
    assert table.shape == shape
    assert table.features.shape[1] == np.prod(shape)


def test_regression_target_is_not_in_the_shape():
    assert train_table(np.ones((20, 3)), "regression", RawWindow(4)).shape == (2, 4, 1)


def test_forecast_comes_right_after_the_window():
    samples = np.arange(6.0)[:, None]
    table = train_table(samples, "forecasting", RawWindow(3, 0.34), Forecast(target=0, horizon=2))
    assert table.features.tolist() == [[0, 1, 2], [1, 2, 3]]
    assert table.targets.tolist() == [[3, 4], [4, 5]]


def test_classes_follow_their_recordings():
    ones = np.ones((4, 1))
    tables = build_tables(dataset((0, ones), (1, 2 * ones), classes=("off", "on")), "classification", RawWindow(2), None)
    assert tables["test"].features[:, 0].tolist() == [1, 1, 2, 2]
    assert tables["test"].targets.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize("window, step", [((128, 0.25), 32), ((10, 1.0), 10), ((10, 0.01), 10)])
def test_window_step(window, step):
    assert RawWindow(*window).step == step


# Short recordings

@pytest.mark.parametrize("task, features, forecast, enough", [
    ("classification", "Generic_32Input_FFTBIN_4Feature_8Frame", None, 256),
    ("classification", RawWindow(8), None, 8),
    ("regression", RawWindow(8), None, 8),
    ("forecasting", RawWindow(8), Forecast(target=0, horizon=3), 11),
])
def test_shortest_recording(task, features, forecast, enough):
    assert len(train_table(SAMPLES[:enough], task, features, forecast).features) == 1
    with pytest.raises(UserError, match="recordings too short in train"):
        train_table(SAMPLES[:enough - 1], task, features, forecast)


def test_short_recordings_are_skipped_with_a_warning(capsys):
    recordings = dataset((None, SAMPLES[:20]), (None, SAMPLES[:5]))
    assert len(build_tables(recordings, "regression", RawWindow(10), None)["train"].features) == 2
    assert capsys.readouterr().err.splitlines()[0] == "warning: skipped 1 short recordings in train"


def test_every_class_needs_a_train_row():
    recordings = dataset((0, SAMPLES[:20]), (1, SAMPLES[:5]), classes=("off", "on"))
    with pytest.raises(UserError, match="no train rows for on"):
        build_tables(recordings, "classification", RawWindow(10), None)
