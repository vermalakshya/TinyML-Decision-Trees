"""Scores a model, and writes it with its test report."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from ..experiment import Experiment
from ..features.timeseries import RawWindow, Table
from ..models.tree_model import TreeModel


def _f1_macro(targets: np.ndarray, answers: np.ndarray) -> float:
    return f1_score(targets, answers, labels=np.unique(targets), average="macro", zero_division=0)


def _rmse(targets: np.ndarray, answers: np.ndarray) -> float:
    return np.sqrt(np.mean((answers.astype(np.float64) - targets)**2))


def _mae(targets: np.ndarray, answers: np.ndarray) -> float:
    return np.mean(np.abs(answers.astype(np.float64) - targets))


def _smape(targets: np.ndarray, answers: np.ndarray) -> float:
    """The error in percent of the average size of the target and the answer, 0 when both are 0."""
    error = np.abs(answers.astype(np.float64) - targets)
    size = (np.abs(answers.astype(np.float64)) + np.abs(targets)) / 2
    return 100 * np.mean(np.divide(error, size, out=np.zeros_like(error), where=size > 0))


SCORES: dict[str, tuple[str, Callable]] = {
    "accuracy": ("Accuracy", accuracy_score),
    "f1_macro": ("F1 (macro)", _f1_macro),
    "rmse": ("RMSE", _rmse),
    "mae": ("MAE", _mae),
    "smape": ("SMAPE (%)", _smape),
}
HIGHER_IS_BETTER = ("accuracy", "f1_macro")


def score(metric: str, targets: np.ndarray, answers: np.ndarray) -> float:
    return float(SCORES[metric][1](targets, answers))


def write_results(model: TreeModel, tables: dict[str, Table], classes: tuple[str, ...], experiment: Experiment) -> Path:
    """Write model.json and report.md into out/<name>/<model type>/, and return that folder."""
    folder = Path("out") / experiment.name / model.type
    folder.mkdir(parents=True, exist_ok=True)
    features = experiment.features
    about = {"name": experiment.name, "features": vars(features) if isinstance(features, RawWindow) else features}
    if classes:
        about["classes"] = classes
    if experiment.forecast:
        about["forecast"] = vars(experiment.forecast)
    model.save(folder / "model.json", about)
    (folder / "report.md").write_text(make_report(model, tables, classes, f"{experiment.name}, {model.type}"), encoding="utf-8")
    return folder


def add_to_report(folder: Path, title: str, header: list[str], rows: list[list[str]]) -> None:
    """Add a section with a table to report.md."""
    with (folder / "report.md").open("a", encoding="utf-8") as report:
        report.write(f"\n## {title}\n\n{_table(header, rows)}")


def make_report(model: TreeModel, tables: dict[str, Table], classes: tuple[str, ...], name: str) -> str:
    """The scores of the model on the test rows."""
    test = tables["test"]
    answers = model.predict(test.features)
    title = f"# Test report: {name}\n\n"
    if model.task == "classification":
        rows = [[SCORES[metric][0], f"{score(metric, test.targets, answers):.3f}"] for metric in ("accuracy", "f1_macro")]
        per_class = _class_table(test.targets, answers, classes)
        confusion = _confusion_table(test.targets, answers, classes)
        return (title + _table(["Metric", "Score"], rows) + "\n## Scores per class\n\n" + per_class
                + "\n## Confusion matrix\n\n" + confusion)

    if model.task == "regression":      # compare with an answer that needs no model
        metrics, simple = ("rmse", "mae"), "Training mean"
        simple_answers = np.full(len(answers), tables["train"].targets.mean())
    else:
        metrics, simple = ("rmse", "mae", "smape"), "Last value"
        simple_answers = np.repeat(test.features[:, [model.newest]], answers.shape[1], axis=1)
    rows = [[SCORES[metric][0], *(f"{score(metric, test.targets, given):.4g}" for given in (answers, simple_answers))]
            for metric in metrics]
    return title + _table(["Metric", "Model", simple], rows)


def _class_table(targets: np.ndarray, answers: np.ndarray, classes: tuple[str, ...]) -> str:
    labels = range(len(classes))
    scores = precision_recall_fscore_support(targets, answers, labels=labels, average=None, zero_division=0)[:3]
    rows = [[name, *(f"{value:.3f}" for value in values)] for name, values in zip(classes, np.transpose(scores))]
    return _table(["Class", "Precision", "Recall", "F1"], rows)


def _confusion_table(targets: np.ndarray, answers: np.ndarray, classes: tuple[str, ...]) -> str:
    """Test rows of each true class (down) by the class the model answered (across)."""
    counts = confusion_matrix(targets, answers, labels=range(len(classes)))
    rows = [[name, *map(str, line)] for name, line in zip(classes, counts)]
    return _table(["True class \\ answer", *classes], rows)


def _table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table with aligned columns."""
    widths = [max(map(len, column)) for column in zip(header, *rows)]
    lines = [header, ["-" * width for width in widths], *rows]
    return "".join("| " + " | ".join(cell.ljust(width) for cell, width in zip(line, widths)) + " |\n" for line in lines)
