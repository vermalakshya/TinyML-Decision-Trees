from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mcutrees import UserError
from mcutrees.experiment import Experiment
from mcutrees.features.timeseries import Forecast, RawWindow, Table
from mcutrees.training.tuning import DEFAULTS, RANGES, Trial, pick, run_trials


def experiment(models, task="classification", features=RawWindow(16), **fields):
    values = dict(split="annotations", ratio=None, forecast=None, tuning=False, trials=3, settings={}, frames_per_tree=None,
                  metric="f1_macro" if task == "classification" else "rmse")
    return Experiment("motor", task, Path("data"), features, models=models, **values | fields)


def tables(classes=3, shape=(2, 16, 1)):
    """Rows that rise faster for every next class."""
    rng = np.random.default_rng(0)
    label = np.arange(240) % classes
    slope = np.tile(np.linspace(0, 1, shape[1] * shape[2]), shape[0])
    features = (rng.normal(size=(240, np.prod(shape))) + 4 * label[:, None] * slope).astype(np.float32)
    return {split: Table(features, label, shape) for split in ("train", "val", "test")}


def trial(score, questions):
    return Trial(SimpleNamespace(questions=questions), {}, score)


# Choosing the best

def test_fewest_questions_among_the_near_best():
    trials = [trial(0.950, 300), trial(0.948, 100), trial(0.940, 10)]
    assert pick(trials, "f1_macro") is trials[1]


def test_lowest_error_wins():
    trials = [trial(1.00, 300), trial(1.015, 100), trial(1.03, 10)]
    assert pick(trials, "rmse") is trials[1]


def test_better_score_breaks_a_tie():
    trials = [trial(0.949, 100), trial(0.950, 100)]
    assert pick(trials, "accuracy") is trials[1]


# Trials

def test_defaults_without_tuning():
    trials = run_trials(tables(), experiment(tuple(DEFAULTS)))
    assert [(trial.model.type, trial.settings) for trial in trials] == list(DEFAULTS.items())


def test_own_settings_replace_the_defaults():
    trials = run_trials(tables(), experiment(("decision_tree", "boosting"), settings={"depth": 2, "rounds": 7}))
    assert trials[0].settings == {**DEFAULTS["decision_tree"], "depth": 2}
    assert trials[1].settings == {**DEFAULTS["boosting"], "depth": 2, "rounds": 7}


def test_tuning_stays_in_the_ranges_and_is_repeatable():
    wanted = experiment(("decision_tree", "boosting"), tuning=True)
    trials = run_trials(tables(), wanted)
    assert len(trials) == 6
    for number, model_type in enumerate(wanted.models):
        for tried in trials[3 * number:][:3]:
            ranges = RANGES[model_type]
            assert tried.settings.keys() == ranges.keys()
            assert all(ranges[key].low <= value <= ranges[key].high for key, value in tried.settings.items())
    assert [tried.settings for tried in run_trials(tables(), wanted)] == [tried.settings for tried in trials]


@pytest.mark.parametrize("features, shape, given, frames, differences_only", [
    ("Generic_32Input_FFTBIN_4Feature_8Frame", (2, 8, 4), None, 1, False),
    ("Generic_32Input_FFTBIN_4Feature_8Frame", (2, 8, 4), 3, 3, False),
    (RawWindow(16), (2, 16, 1), None, 2, False),
    ("Generic_128Input_RAW_128Feature_1Frame", (2, 128, 1), None, 16, True),
])
def test_frames_per_tree(features, shape, given, frames, differences_only):
    wanted = experiment(("shared_boosting",), features=features, frames_per_tree=given, settings={"rounds": 2})
    view = run_trials(tables(shape=shape), wanted)[0].model.view
    assert view.frames == frames
    assert bool((view.questions[:, 1] >= 0).all()) == differences_only


def test_forecasts_start_from_the_newest_sample():
    """A steady rise goes far outside the training range."""
    def table(start):
        samples = start + np.arange(200.0)
        rows = np.stack([samples[at:at + 6] for at in range(190)]).astype(np.float32)
        return Table(np.concatenate([-rows, rows], axis=1), rows[:, -1:] + np.float32([1, 2]), (2, 6, 1))
    wanted = experiment(("boosting",), "forecasting", RawWindow(6), forecast=Forecast(target=1, horizon=2))
    trained = run_trials({"train": table(0), "val": table(5000)}, wanted)[0]
    assert trained.model.newest == 11
    assert trained.score < 0.01


@pytest.mark.parametrize("models, classes, shape, frames_per_tree, message", [
    (("compressed_boosting",), 2, (2, 16, 1), None, "compressed_boosting needs 3 or more classes"),
    (("shared_boosting",), 3, (2, 1, 16), None, "shared_boosting needs several time steps"),
    (("shared_boosting",), 3, (2, 16, 1), 17, "invalid frames_per_tree '17'"),
])
def test_model_type_must_fit(models, classes, shape, frames_per_tree, message):
    with pytest.raises(UserError) as error:
        run_trials(tables(classes, shape), experiment(models, frames_per_tree=frames_per_tree))
    assert str(error.value) == message


def test_settings_of_other_models_warn(capsys):
    run_trials(tables(), experiment(("decision_tree",), settings={"rounds": 5, "depth": 2}))
    assert capsys.readouterr().err == "warning: rounds ignored by decision_tree\n"
