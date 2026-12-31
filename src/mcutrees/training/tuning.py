"""Trains the models of an experiment and chooses the best on the validation rows."""

import math
import sys
from dataclasses import dataclass, replace

import numpy as np

from .. import UserError
from ..experiment import Experiment
from ..features.timeseries import Table
from ..models import decision_tree
from ..models.boosting import compressed, shared, standard
from ..models.tree_model import SEED, TreeModel
from .evaluation import HIGHER_IS_BETTER, score

TRAINERS = {
    "decision_tree": decision_tree.train,
    "boosting": standard.train,
    "compressed_classification": compressed.train,
    "shared_boosting": shared.train,
    "shared_compressed_classification": shared.train_compressed,
}

DEFAULTS = {
    "decision_tree": {"depth": 8, "min_rows_per_leaf": 5},
    "boosting": {"rounds": 40, "depth": 4, "leaves_per_tree": 16, "learning_rate": 0.2, "min_rows_per_leaf": 5},
    "compressed_classification": {
        "rounds": 60, "depth": 5, "leaves_per_tree": 16, "learning_rate": 0.3, "min_rows_per_leaf": 5,
    },
    "shared_boosting": {"rounds": 40, "depth": 4, "learning_rate": 0.2, "min_rows_per_leaf": 20},
    "shared_compressed_classification": {"rounds": 40, "depth": 4, "learning_rate": 0.2, "min_rows_per_leaf": 20},
}


@dataclass(frozen=True)
class Range:
    low: float
    high: float
    log: bool = False           # small values are tried as often as large ones

    def draw(self, rng: np.random.Generator) -> float:
        whole = isinstance(self.low, int)
        if self.log:
            value = math.exp(rng.uniform(math.log(self.low), math.log(self.high)))
            return round(value) if whole else float(f"{value:.4g}")
        return int(rng.integers(self.low, self.high + 1))


RANGES = {
    "decision_tree": {"depth": Range(2, 8), "min_rows_per_leaf": Range(1, 50, log=True)},
    "boosting": {
        "rounds": Range(10, 60),
        "depth": Range(2, 6),
        "leaves_per_tree": Range(4, 31, log=True),
        "learning_rate": Range(0.05, 0.5, log=True),
        "min_rows_per_leaf": Range(1, 50, log=True),
    },
    "compressed_classification": {
        "rounds": Range(5, 100),
        "depth": Range(2, 6),
        "leaves_per_tree": Range(4, 31, log=True),
        "learning_rate": Range(0.05, 0.5, log=True),
        "min_rows_per_leaf": Range(1, 50, log=True),
    },
    "shared_boosting": {
        "rounds": Range(5, 60),
        "depth": Range(2, 5),
        "learning_rate": Range(0.1, 0.5, log=True),
        "min_rows_per_leaf": Range(5, 200, log=True),
    },
    "shared_compressed_classification": {
        "rounds": Range(5, 100),
        "depth": Range(2, 5),
        "learning_rate": Range(0.1, 0.5, log=True),
        "min_rows_per_leaf": Range(5, 200, log=True),
    },
}
VALUE_RANGES = {                # these replace the ones above for regression and forecasting
    "decision_tree": {"depth": Range(3, 12)},
    "boosting": {"rounds": Range(20, 150)},
    "shared_boosting": {"rounds": Range(20, 150)},
}


@dataclass(frozen=True)
class Trial:
    model: TreeModel
    settings: dict
    score: float                # on the validation rows


def run_trials(tables: dict[str, Table], experiment: Experiment) -> list[Trial]:
    """Train every listed model type: with random settings, or once if the experiment does not tune."""
    extra = {model_type: _extra_settings(model_type, tables["train"], experiment) for model_type in experiment.models}
    trials = []
    for model_type in experiment.models:
        for number, settings in enumerate(_all_settings(model_type, experiment), start=1):
            settings |= extra[model_type]
            model = _train(model_type, tables["train"], settings, experiment)
            answers = model.predict(tables["val"].features)
            trials.append(Trial(model, settings, score(experiment.metric, tables["val"].targets, answers)))
            print(f"\r{model_type:<34}{number} trained", end="", flush=True)
        best = _best([trial.score for trial in trials if trial.model.type == model_type], experiment.metric)
        print(f", best validation {experiment.metric} {best:.4g}")
    return trials


def pick(trials: list[Trial], metric: str) -> Trial:
    """The model with the fewest questions among those that score nearly as well as the best one."""
    best = _best([trial.score for trial in trials], metric)
    if metric in HIGHER_IS_BETTER:
        near_best = [trial for trial in trials if trial.score >= best - 0.003]
        return min(near_best, key=lambda trial: (trial.model.questions, -trial.score))
    near_best = [trial for trial in trials if trial.score <= best * 1.02]
    return min(near_best, key=lambda trial: (trial.model.questions, trial.score))


def _best(scores: list[float], metric: str) -> float:
    return max(scores) if metric in HIGHER_IS_BETTER else min(scores)


def _all_settings(model_type: str, experiment: Experiment) -> list[dict]:
    defaults = DEFAULTS[model_type]
    if not experiment.tuning:
        for key in sorted(experiment.settings.keys() - defaults.keys()):
            print(f"warning: {key} ignored by {model_type}", file=sys.stderr)
        return [{key: experiment.settings.get(key, default) for key, default in defaults.items()}]
    ranges = RANGES[model_type]
    if experiment.task != "classification":
        ranges = ranges | VALUE_RANGES[model_type]
    rng = np.random.default_rng(SEED)
    return [{key: allowed.draw(rng) for key, allowed in ranges.items()} for _ in range(experiment.trials)]


def _extra_settings(model_type: str, table: Table, experiment: Experiment) -> dict:
    """Check that the model type fits the rows, and add what the tuning does not change."""
    if "compressed" in model_type and table.targets.max() < 2:
        raise UserError(f"{model_type} needs 3 or more classes")
    if "shared" not in model_type:
        return {}

    _, frames, values = table.shape
    if values > 1:              # a preset, which has its own frames
        if frames == 1:
            raise UserError(f"{model_type} needs a preset with several frames")
        return {}
    if frames % experiment.frames_per_window:       # raw samples
        raise UserError(f"{frames} samples cannot be divided into {experiment.frames_per_window} frames")
    return {"frames_per_window": experiment.frames_per_window}


def _train(model_type: str, table: Table, settings: dict, experiment: Experiment) -> TreeModel:
    train = TRAINERS[model_type]
    if experiment.task != "forecasting":
        return train(table, settings)
    # Trees cannot answer outside the range of their targets, so they learn the change from the newest sample
    newest = (experiment.forecast.target + 1) * table.shape[1] - 1
    change = table.targets - table.features[:, [newest]]
    return replace(train(replace(table, targets=change), settings), newest=newest)
