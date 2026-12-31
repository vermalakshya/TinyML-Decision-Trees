from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mcutrees import UserError
from mcutrees.experiment import Experiment
from mcutrees.features.timeseries import Forecast, RawWindow, Table
from mcutrees.training.tuning import DEFAULTS, RANGES, Trial, pick, run_trials


def experiment(models, task="classification", features=RawWindow(16), **fields):
    values = dict(split="annotations", ratio=None, forecast=None, tuning=False, trials=3, settings={}, frames_per_window=8,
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
    assert [trial.model.type for trial in trials] == list(DEFAULTS)
    for trained in trials:
        frames = {"frames_per_window": 8} if "shared" in trained.model.type else {}
        assert trained.settings == DEFAULTS[trained.model.type] | frames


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


@pytest.mark.parametrize("shape, frames_per_window, frames, step", [
    ((2, 4, 5), 8, 4, 5),           # the frames of a preset stay as they are
    ((2, 128, 1), 8, 8, 16),        # raw samples
    ((2, 128, 1), 16, 16, 8),
])
@pytest.mark.parametrize("model_type", ["shared_boosting", "shared_compressed_classification"])
def test_shared_trees_run_on_frames_that_do_not_overlap(model_type, shape, frames_per_window, frames, step):
    wanted = experiment((model_type,), frames_per_window=frames_per_window, settings={"rounds": 2})
    model = run_trials(tables(shape=shape), wanted)[0].model
    assert (model.frames, model.step) == (frames, step)
    first = np.arange(np.prod(shape)).reshape(shape[0], frames, step)[:, 0]
    assert all(np.isin(tree.feature[tree.feature >= 0], first).all() for tree in model.trees)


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


@pytest.mark.parametrize("models, classes, shape, frames_per_window, message", [
    (("compressed_classification",), 2, (2, 16, 1), 8, "compressed_classification needs 3 or more classes"),
    (("shared_compressed_classification",), 2, (2, 16, 1), 8, "shared_compressed_classification needs 3 or more classes"),
    (("shared_boosting",), 3, (2, 1, 16), 8, "shared_boosting needs a preset with several frames"),
    (("shared_boosting",), 3, (2, 16, 1), 5, "16 samples cannot be divided into 5 frames"),
])
def test_model_type_must_fit(models, classes, shape, frames_per_window, message):
    with pytest.raises(UserError) as error:
        run_trials(tables(classes, shape), experiment(models, frames_per_window=frames_per_window))
    assert str(error.value) == message


def test_settings_of_other_models_warn(capsys):
    run_trials(tables(), experiment(("decision_tree",), settings={"rounds": 5, "depth": 2}))
    assert capsys.readouterr().err == "warning: rounds ignored by decision_tree\n"
