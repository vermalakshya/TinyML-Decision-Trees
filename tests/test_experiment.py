from pathlib import Path

import pytest
import yaml

from mcutrees import UserError
from mcutrees.experiment import load_experiment
from mcutrees.features.timeseries import Forecast, RawWindow

PRESET = "Generic_256Input_FFTBIN_16Feature_8Frame"
CLASSIFICATION = {
    "name": "motor", "task": "classification", "dataset": "data/motor", "features": PRESET, "models": ["shared_boosting"],
}
REGRESSION = {
    **CLASSIFICATION, "task": "regression", "features": {"frame_size": 128, "stride_size": 0.25}, "models": ["boosting"],
}
FORECASTING = {**REGRESSION, "task": "forecasting", "forecast": {"target": 5, "horizon": 2}}


@pytest.fixture
def load(tmp_path):
    def write_and_load(settings):
        path = tmp_path / "experiment.yaml"
        path.write_text(yaml.safe_dump(settings), encoding="utf-8")
        return load_experiment(path)
    return write_and_load


def test_defaults(load):
    experiment = load(CLASSIFICATION)
    assert experiment.features == PRESET
    assert experiment.split == "amongst_files"
    assert experiment.ratio == (0.6, 0.3, 0.1)
    assert experiment.forecast is None
    assert (experiment.tuning, experiment.trials, experiment.settings) == (True, 25, {})
    assert experiment.frames_per_window == 8
    assert experiment.metric == "f1_macro"


def test_regression_uses_raw_windows(load):
    assert load(REGRESSION).features == RawWindow(128, 0.25)


def test_forecasting(load):
    assert load(FORECASTING).forecast == Forecast(target=5, horizon=2)


@pytest.mark.parametrize("split", ["amongst_files", "within_files"])
def test_custom_ratio(load, split):
    experiment = load({**CLASSIFICATION, "split": split, "ratio": [0.7, 0.2, 0.1]})
    assert (experiment.split, experiment.ratio) == (split, (0.7, 0.2, 0.1))


def test_own_settings_without_tuning(load):
    experiment = load({**CLASSIFICATION, "tuning": False, "settings": {"depth": 3, "learning_rate": 1}})
    assert (experiment.tuning, experiment.settings) == (False, {"depth": 3, "learning_rate": 1})


def test_annotations_ignore_ratio_with_a_warning(load, capsys):
    assert load({**CLASSIFICATION, "split": "annotations", "ratio": [0.6, 0.3, 0.1]}).ratio is None
    assert capsys.readouterr().err == "warning: ratio ignored\n"


def test_annotations_without_ratio_do_not_warn(load, capsys):
    assert load({**CLASSIFICATION, "split": "annotations"}).ratio is None
    assert capsys.readouterr().err == ""


def test_trials_without_tuning_warn(load, capsys):
    load({**CLASSIFICATION, "tuning": False, "trials": 5})
    assert capsys.readouterr().err == "warning: trials ignored, tuning is false\n"


@pytest.mark.parametrize("features, model, warns", [
    ({"frame_size": 64}, "shared_boosting", False),
    ("Generic_128Input_RAW_128Feature_1Frame", "shared_boosting", False),
    ({"frame_size": 64}, "boosting", True),
    (PRESET, "shared_boosting", True),      # it has its own frames
])
def test_frames_per_window(load, capsys, features, model, warns):
    settings = {**CLASSIFICATION, "features": features, "models": [model], "frames_per_window": 16}
    assert load(settings).frames_per_window == 16
    warning = "warning: frames_per_window ignored, only shared models with raw samples use it\n"
    assert capsys.readouterr().err == (warning if warns else "")


@pytest.mark.parametrize("settings, message", [
    ({"name": "motor"}, "missing task"),
    ({**CLASSIFICATION, "models": None}, "missing models"),
    ({**CLASSIFICATION, "models": "boosting"}, "invalid models 'boosting'"),
    ({**CLASSIFICATION, "models": []}, "invalid models '[]'"),
    ({**CLASSIFICATION, "models": ["xgboost"]}, "unknown model 'xgboost'"),
    ({**CLASSIFICATION, "models": ["boosting", "boosting"]}, "boosting is listed twice"),
    ({**REGRESSION, "models": ["compressed_classification"]}, "compressed_classification needs task: classification"),
    ({**FORECASTING, "models": ["shared_boosting"]}, "shared_boosting needs task: classification or regression"),
    ({**CLASSIFICATION, "tuning": "no way"}, "invalid tuning 'no way'"),
    ({**CLASSIFICATION, "trials": 0}, "invalid trials '0'"),
    ({**CLASSIFICATION, "settings": {"depth": 3}}, "settings needs tuning: false"),
    ({**CLASSIFICATION, "tuning": False, "settings": 3}, "invalid settings '3'"),
    ({**CLASSIFICATION, "tuning": False, "settings": {"trees": 3}}, "unknown setting 'trees'"),
    ({**CLASSIFICATION, "tuning": False, "settings": {"rounds": 0}}, "invalid rounds '0'"),
    ({**CLASSIFICATION, "tuning": False, "settings": {"depth": 0}}, "invalid depth '0'"),
    ({**CLASSIFICATION, "tuning": False, "settings": {"leaves_per_tree": 1}}, "invalid leaves_per_tree '1'"),
    ({**CLASSIFICATION, "tuning": False, "settings": {"learning_rate": 1.5}}, "invalid learning_rate '1.5'"),
    ({**CLASSIFICATION, "tuning": False, "settings": {"min_rows_per_leaf": 2.5}}, "invalid min_rows_per_leaf '2.5'"),
    ({**CLASSIFICATION, "frames_per_window": 1}, "invalid frames_per_window '1'"),
    ({**CLASSIFICATION, "metric": "rmse"}, "invalid metric 'rmse'"),
    ({**REGRESSION, "metric": "smape"}, "invalid metric 'smape'"),
    ({**CLASSIFICATION, "spilt": "within_files"}, "unknown setting 'spilt'"),
    ({**CLASSIFICATION, "name": "my motor"}, "invalid name 'my motor'"),
    ({**CLASSIFICATION, "dataset": 5}, "invalid dataset '5'"),
    ({**CLASSIFICATION, "task": "clustering"}, "invalid task 'clustering'"),
    ({**CLASSIFICATION, "split": ["within_files"]}, "invalid split '['within_files']'"),
    ({**CLASSIFICATION, "ratio": [0.6, 0.3, 0.2]}, "invalid ratio '[0.6, 0.3, 0.2]'"),
    ({**CLASSIFICATION, "ratio": [1.0, 0.0, 0.0]}, "invalid ratio '[1.0, 0.0, 0.0]'"),
    ({**CLASSIFICATION, "ratio": 0.6}, "invalid ratio '0.6'"),
    ({**CLASSIFICATION, "features": 256}, "invalid features '256'"),
    ({**CLASSIFICATION, "features": "FFT_256"}, "unknown preset 'FFT_256'"),
    ({**CLASSIFICATION, "features": {"stride_size": 0.5}}, "missing frame_size"),
    ({**CLASSIFICATION, "features": {"frame_size": 1.5}}, "invalid frame_size '1.5'"),
    ({**CLASSIFICATION, "features": {"frame_size": 8, "stride_size": 2}}, "invalid stride_size '2'"),
    ({**REGRESSION, "features": PRESET}, "regression needs raw windows"),
    ({**REGRESSION, "forecast": {"target": 0}}, "forecast needs task: forecasting"),
    ({**REGRESSION, "task": "forecasting"}, "missing forecast"),
    ({**FORECASTING, "forecast": {"horizon": 1}}, "missing target"),
    ({**FORECASTING, "forecast": {"target": -1}}, "invalid target '-1'"),
    ({**FORECASTING, "forecast": {"target": 0, "horizon": 0}}, "invalid horizon '0'"),
])
def test_mistakes(load, settings, message):
    with pytest.raises(UserError) as error:
        load(settings)
    assert str(error.value) == message


@pytest.mark.parametrize("text, message", [
    ("name: [", "invalid YAML in"),
    ("", "no settings in"),
])
def test_broken_file(tmp_path, text, message):
    path = tmp_path / "broken.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(UserError, match=message):
        load_experiment(path)


def test_example_is_valid():
    example = Path(__file__).parents[1] / "experiments" / "example.yaml"
    assert load_experiment(example).name == "my_motor"
