"""Step 3: the files for the firmware project."""

from pathlib import Path

from ..experiment import Experiment
from ..features.timeseries import Table
from ..models.tree_model import TreeModel
from ..preprocessing.data_loader import Dataset
from .feature_config import make_feature_config
from .model_code import make_model_code
from .test_vector import make_test_vector

FILES = ("model.h", "model.c", "user_input_config.h", "test_vector.c")


def write_firmware(folder: Path, model: TreeModel, tables: dict[str, Table], dataset: Dataset, experiment: Experiment) -> None:
    """Write all FILES into `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:      # of an earlier run: they must not stay if this model does not fit
        (folder / name).unlink(missing_ok=True)
    header, code = make_model_code(model, dataset.classes, experiment)
    config = make_feature_config(model, dataset.classes, experiment)
    vector = make_test_vector(model, tables, dataset, experiment)
    for name, text in zip(FILES, (header, code, config, vector)):
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
