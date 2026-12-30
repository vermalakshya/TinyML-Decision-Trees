"""Command line entry point: runs the steps of an experiment in order."""

import argparse
import sys
from pathlib import Path

from . import UserError
from .experiment import Experiment, load_experiment
from .features.timeseries import RawWindow, Table, build_tables
from .firmware import write_firmware
from .firmware.verification import Memory, format_size, verify
from .preprocessing.data_loader import Dataset, load_dataset
from .training.evaluation import add_to_report, write_results
from .training.tuning import Trial, pick, run_trials


def _describe(experiment: Experiment) -> str:
    """The settings of the experiment as text."""
    features, forecast = experiment.features, experiment.forecast
    if isinstance(features, RawWindow):
        features = f"raw windows of {features.frame_size} samples, stride {features.stride_size}"
    split = experiment.split
    if experiment.ratio:
        split += " " + " / ".join(f"{share:g}" for share in experiment.ratio)
    lines = [
        ("name", experiment.name),
        ("task", experiment.task),
        ("dataset", experiment.dataset.as_posix()),
        ("features", features),
        ("split", split),
        ("models", ", ".join(experiment.models)),
    ]
    if forecast:
        lines.append(("forecast", f"column {forecast.target}, next {forecast.horizon}"))
    return "\n".join(f"{key:<10}{value}" for key, value in lines)


def _describe_tables(dataset: Dataset, tables: dict[str, Table]) -> str:
    """The size of every split as a text table."""
    signals = f"{'classes':<10}{', '.join(dataset.classes)}\n" if dataset.classes else ""
    lines = [f"{'split':<10}{'files':>8}{'samples':>12}{'rows':>10}{'features':>10}"]
    for split, table in tables.items():
        recordings = dataset.splits[split]
        samples = sum(len(recording.samples) for recording in recordings)
        rows, features = table.features.shape
        lines.append(f"{split:<10}{len(recordings):>8}{samples:>12}{rows:>10}{features:>10}")
    return f"{signals}{'columns':<10}{dataset.columns}\n\n" + "\n".join(lines)


def _load_data(experiment: Experiment) -> Dataset:
    """Read the dataset and check that the forecast column exists."""
    dataset = load_dataset(experiment.dataset, experiment.task, experiment.split, experiment.ratio)
    forecast = experiment.forecast
    if forecast and forecast.target >= dataset.columns:
        raise UserError(f"invalid target '{forecast.target}', the dataset has {dataset.columns} columns")
    return dataset


def _describe_best(best: Trial) -> str:
    """The chosen model and its settings as text."""
    settings = ", ".join(f"{key} {value}" for key, value in best.settings.items())
    return f"{'model':<10}{best.model.type}, {best.model.questions} questions\n{'settings':<10}{settings}"


def _describe_memory(memory: Memory) -> dict[str, str]:
    """The memory sizes of a model, by name."""
    live = {"Flash for predict_live": f"+ {format_size(memory.live)}"} if memory.live else {}
    return {
        "Flash": format_size(memory.flash),
        **live,
        "RAM": format_size(memory.ram),
        "Stack": format_size(memory.stack),
        "Input": format_size(memory.input),
    }


def _write_model(best: Trial, tables: dict[str, Table], dataset: Dataset, experiment: Experiment) -> None:
    """Write the results and the firmware of one model type."""
    print(f"\n{_describe_best(best)}")
    folder = write_results(best.model, tables, dataset.classes, experiment)
    print(f"{'saved':<10}{folder.as_posix()}/model.json, {folder.as_posix()}/report.md")
    write_firmware(folder / "firmware", best.model, tables, dataset, experiment)
    print(f"{'firmware':<10}{folder.as_posix()}/firmware/")
    if memory := verify(folder / "firmware" / "model.c", best.model):
        sizes = _describe_memory(memory)
        add_to_report(folder, "Memory", list(sizes), [list(sizes.values())])
        print(f"{'memory':<10}{', '.join(f'{name.lower()} {size}' for name, size in sizes.items())}")


def main(arguments: list[str] | None = None) -> int:
    """Run the experiment file given on the command line. Returns 0, or 1 after an error."""
    parser = argparse.ArgumentParser(prog="run.py", description="Run an experiment.")
    parser.add_argument("experiment", type=Path, help="path to an experiment file")
    options = parser.parse_args(arguments)
    try:
        experiment = load_experiment(options.experiment)
        print(_describe(experiment))
        dataset = _load_data(experiment)
        tables = build_tables(dataset, experiment.task, experiment.features, experiment.forecast)
        print(_describe_tables(dataset, tables) + "\n")
        trials = run_trials(tables, experiment)
    except UserError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    failed = False
    for model_type in experiment.models:
        best = pick([trial for trial in trials if trial.model.type == model_type], experiment.metric)
        try:
            _write_model(best, tables, dataset, experiment)
        except UserError as error:      # such as a model that does not fit; the others can still be written
            print(f"error: {model_type}: {error}", file=sys.stderr)
            failed = True
    return int(failed)
