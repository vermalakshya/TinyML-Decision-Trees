"""Makes user_input_config.h: the settings of the SDK's feature extraction, in the format of the SDK's AI examples.

With them the SDK calculates the features that the model was trained on. Without a preset it only copies the samples.
"""

import math

from ..experiment import Experiment
from ..features.timeseries import PRESETS, RawWindow, TimeSeriesFeatures
from ..models.tree_model import TreeModel
from .model_code import TEMPLATES

STEPS = {       # the steps of presets.yaml that the SDK has a switch for, in the order in which it runs them
    "RAW_FE": "FE_RAW",
    "WINDOWING": "FE_WIN",
    "FFT_FE": "FE_FFT",
    "NORMALIZE": "FE_NORMALIZE",
    "DC_REMOVE": "FE_DC_REM",
    "BINNING": "FE_BIN",
    "LOG_DB": "FE_LOG",
    "CONCAT": "FE_CONCAT",
}


def make_feature_config(model: TreeModel, classes: tuple[str, ...], experiment: Experiment) -> str:
    features = experiment.features
    signals, outputs = model.shape[0], len(classes) or len(model.base)
    if isinstance(features, RawWindow):
        preset, steps = None, []
        settings = _sizes(signals, features.frame_size, features.frame_size, 1, outputs)
    else:
        preset = features
        steps = [switch for step, switch in STEPS.items() if step in PRESETS[preset]["transforms"]]
        settings = _preset_settings(TimeSeriesFeatures(PRESETS[preset]), steps, signals, outputs)
    return TEMPLATES.get_template("user_input_config.h").render(
        name=experiment.name, preset=preset, steps=steps, settings=settings,
    )


def _sizes(signals: int, frame_size: int, values_per_frame: int, frames: int, outputs: int) -> dict[str, object]:
    return {
        "FE_VARIABLES": signals,
        "FE_FRAME_SIZE": frame_size,
        "FE_HL": 1,
        "FE_FEATURE_SIZE_PER_FRAME": values_per_frame,
        "FE_STACKING_CHANNELS": signals,
        "FE_STACKING_FRAME_WIDTH": values_per_frame * frames,
        "FE_NN_OUT_SIZE": outputs,
    }


def _preset_settings(preset: TimeSeriesFeatures, steps: list[str], signals: int, outputs: int) -> dict[str, object]:
    frames = preset.num_frame_concat
    settings = _sizes(signals, preset.frame_size, preset.feature_size_per_frame, frames, outputs)
    settings |= {"FE_OFFSET": 0, "FE_SCALE": 1}
    if "FE_FFT" in steps:
        settings |= {"FE_FFT_STAGES": int(math.log2(preset.frame_size)), "FE_MIN_FFT_BIN": preset.min_bin}
    if "FE_BIN" in steps:
        settings |= {"FE_FFT_BIN_SIZE": preset.bin_size, "FE_BIN_NORMALIZE": int(preset.normalize_bin)}
    if "FE_LOG" in steps:
        base = "2.71828183" if preset.log_base == "e" else preset.log_base
        settings |= {"FE_LOG_MUL": preset.log_mul, "FE_LOG_BASE": base, "FE_LOG_TOL": f"{preset.log_threshold:g}"}
    return settings | {"FE_NUM_FRAME_CONCAT": frames}
