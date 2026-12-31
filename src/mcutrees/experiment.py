"""Reads and checks an experiment file."""

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import UserError
from .features.timeseries import PRESETS, Forecast, RawWindow

SPLITS = ("amongst_files", "within_files", "annotations")
DEFAULT_RATIO = (0.6, 0.3, 0.1)
MODELS = {                      # and the tasks they can do
    "decision_tree": ("classification", "regression", "forecasting"),
    "boosting": ("classification", "regression", "forecasting"),
    "compressed_classification": ("classification",),
    "shared_boosting": ("classification", "regression"),
    "shared_compressed_classification": ("classification",),
}
METRICS = {                     # of each task, the default first
    "classification": ("f1_macro", "accuracy"),
    "regression": ("rmse", "mae"),
    "forecasting": ("rmse", "mae", "smape"),
}

REQUIRED = ("name", "task", "dataset", "features", "models")
OPTIONAL = ("split", "ratio", "forecast", "tuning", "trials", "settings", "frames_per_window", "metric")


@dataclass(frozen=True)
class Experiment:
    name: str
    task: str
    dataset: Path
    features: str | RawWindow   # a preset name or raw windows
    split: str
    ratio: tuple[float, float, float] | None    # None when split is "annotations"
    forecast: Forecast | None                   # only for forecasting
    models: tuple[str, ...]
    tuning: bool
    trials: int                 # per model type, when tuning
    settings: dict[str, float]  # replace the defaults when not tuning
    frames_per_window: int      # shared models cut a window of raw samples into this many frames
    metric: str                 # chooses the best settings


def load_experiment(path: Path) -> Experiment:
    """Read and check an experiment file."""
    settings = _read_yaml(path)
    _check_keys(settings, REQUIRED, OPTIONAL)

    name = settings["name"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z]\w*", name, re.ASCII):
        raise UserError(f"invalid name '{name}'")

    dataset = settings["dataset"]
    if not isinstance(dataset, str) or not dataset.strip():
        raise UserError(f"invalid dataset '{dataset}'")

    task = _choice(settings["task"], tuple(METRICS), "task")
    split = _choice(settings.get("split", SPLITS[0]), SPLITS, "split")
    models = _models(settings["models"], task)
    tuning = settings.get("tuning", True)
    if not isinstance(tuning, bool):
        raise UserError(f"invalid tuning '{tuning}'")
    trials = settings.get("trials", 25)
    if not _is_whole(trials, 1):
        raise UserError(f"invalid trials '{trials}'")
    if "trials" in settings and not tuning:
        print("warning: trials ignored, tuning is false", file=sys.stderr)

    return Experiment(
        name=name,
        task=task,
        dataset=Path(dataset),
        features=_features(settings["features"], task),
        split=split,
        ratio=_ratio(settings.get("ratio"), split),
        forecast=_forecast(settings.get("forecast"), task),
        models=models,
        tuning=tuning,
        trials=trials,
        settings=_model_settings(settings.get("settings"), tuning),
        frames_per_window=_frames_per_window(settings, models),
        metric=_choice(settings.get("metric", METRICS[task][0]), METRICS[task], "metric"),
    )


def _read_yaml(path: Path) -> dict:
    """The settings in the file."""
    try:
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError:
        raise UserError(f"cannot read {path}") from None
    except (yaml.YAMLError, UnicodeDecodeError):
        raise UserError(f"invalid YAML in {path}") from None
    if not isinstance(settings, dict):
        raise UserError(f"no settings in {path}")
    return settings


def _features(value: object, task: str) -> str | RawWindow:
    """Check the features: a preset name or raw windows."""
    if isinstance(value, dict):
        _check_keys(value, ("frame_size",), ("stride_size",))
        window = RawWindow(**value)
        if not _is_whole(window.frame_size, 1):
            raise UserError(f"invalid frame_size '{window.frame_size}'")
        if not _is_number(window.stride_size) or not 0 < window.stride_size <= 1:
            raise UserError(f"invalid stride_size '{window.stride_size}'")
        return window
    if not isinstance(value, str):
        raise UserError(f"invalid features '{value}'")
    if task != "classification":
        raise UserError(f"{task} needs raw windows")
    if value not in PRESETS:
        raise UserError(f"unknown preset '{value}'")
    return value


def _ratio(value: object, split: str) -> tuple[float, float, float] | None:
    """Check the train, val and test shares, or take the default."""
    if split == "annotations":
        if value is not None:
            print("warning: ratio ignored", file=sys.stderr)
        return None
    if value is None:
        return DEFAULT_RATIO
    valid = isinstance(value, list) and len(value) == 3 and all(_is_number(v) and v > 0 for v in value)
    if not valid or not math.isclose(sum(value), 1, abs_tol=1e-6):
        raise UserError(f"invalid ratio '{value}'")
    return tuple(value)


def _forecast(value: object, task: str) -> Forecast | None:
    """Check the forecast column and how many values to predict."""
    if task != "forecasting":
        if value is not None:
            raise UserError("forecast needs task: forecasting")
        return None
    if not isinstance(value, dict):
        raise UserError("missing forecast")
    _check_keys(value, ("target",), ("horizon",))
    forecast = Forecast(**value)
    if not _is_whole(forecast.target, 0):
        raise UserError(f"invalid target '{forecast.target}'")
    if not _is_whole(forecast.horizon, 1):
        raise UserError(f"invalid horizon '{forecast.horizon}'")
    return forecast


def _models(value: object, task: str) -> tuple[str, ...]:
    """Check the list of model types."""
    if not isinstance(value, list) or not value:
        raise UserError(f"invalid models '{value}'")
    for number, model in enumerate(value):
        if model not in MODELS:
            raise UserError(f"unknown model '{model}'")
        if model in value[:number]:
            raise UserError(f"{model} is listed twice")
        if task not in MODELS[model]:
            raise UserError(f"{model} needs task: {' or '.join(MODELS[model])}")
    return tuple(value)


def _model_settings(value: object, tuning: bool) -> dict[str, float]:
    """Check your own model settings, used without tuning."""
    if value is None:
        return {}
    if tuning:
        raise UserError("settings needs tuning: false")
    if not isinstance(value, dict):
        raise UserError(f"invalid settings '{value}'")
    valid = {
        "rounds": lambda v: _is_whole(v, 1),
        "depth": lambda v: _is_whole(v, 1),
        "leaves_per_tree": lambda v: _is_whole(v, 2),
        "learning_rate": lambda v: _is_number(v) and 0 < v <= 1,
        "min_rows_per_leaf": lambda v: _is_whole(v, 1),
    }
    _check_keys(value, (), tuple(valid))
    for key, setting in value.items():
        if not valid[key](setting):
            raise UserError(f"invalid {key} '{setting}'")
    return value


def _frames_per_window(settings: dict, models: tuple[str, ...]) -> int:
    """Check frames_per_window. Only shared models cut the window into frames, and an FFT preset already has frames."""
    frames = settings.get("frames_per_window", 8)
    if not _is_whole(frames, 2):
        raise UserError(f"invalid frames_per_window '{frames}'")
    raw = isinstance(settings["features"], dict) or "RAW" in settings["features"]
    if "frames_per_window" in settings and not (raw and any("shared" in model for model in models)):
        print("warning: frames_per_window ignored, only shared models with raw samples use it", file=sys.stderr)
    return frames


def _check_keys(settings: dict, required: tuple[str, ...], optional: tuple[str, ...]) -> None:
    """Stop at a misspelled or a missing setting."""
    for key in settings:
        if key not in required + optional:
            raise UserError(f"unknown setting '{key}'")
    for key in required:
        if settings.get(key) is None:
            raise UserError(f"missing {key}")


def _choice(value: object, allowed: tuple[str, ...], key: str) -> str:
    """Stop at a value that is not one of the allowed ones."""
    if value not in allowed:
        raise UserError(f"invalid {key} '{value}'")
    return value


def _is_number(value: object) -> bool:
    """True for a number. True and False do not count."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_whole(value: object, least: int) -> bool:
    """True for a whole number of at least `least`."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= least
