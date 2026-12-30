#################################################################################
# Copyright (c) 2023-2026, Texas Instruments
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#################################################################################

"""TensorLab's time series features, and the tables of feature rows made with them.

TimeSeriesFeatures holds the calculations of TensorLab 1.4.0 (timeseries_dataset.py), copied line for line for the steps
that presets.yaml uses. The AM13 SDK computes the same steps on the chip.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from numpy.lib.stride_tricks import sliding_window_view

from .. import UserError
from ..preprocessing.data_loader import Dataset, Recording

PRESETS = yaml.safe_load(Path(__file__).with_name("presets.yaml").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class RawWindow:
    """Windows of raw samples, used as features directly."""

    frame_size: int
    stride_size: float = 1.0    # step between windows, as a share of frame_size

    @property
    def step(self) -> int:
        """Samples from one window to the next. TensorLab does not overlap windows when the share is below one sample."""
        return int(self.frame_size * self.stride_size) or self.frame_size


@dataclass(frozen=True)
class Forecast:
    target: int                 # column to predict, counted from 0 without time columns
    horizon: int = 1            # number of future values


@dataclass(frozen=True)
class Table:
    """The feature rows of one split."""

    features: np.ndarray        # [rows, features], all values of the first signal, then of the second, ...
    targets: np.ndarray         # [rows]: class index or value; [rows, horizon] for forecasting
    shape: tuple[int, int, int]     # signals, frames, values per frame; a raw sample is a frame of one value
    source: np.ndarray | None = None    # [rows, 2]: recording of the split, and where the newest frame starts in it


def build_tables(dataset: Dataset, task: str, features: str | RawWindow, forecast: Forecast | None) -> dict[str, Table]:
    """Turn every recording into feature rows. Recordings too short for one row are skipped."""
    tables = {}
    for split, recordings in dataset.splits.items():
        parts = [_build_rows(number, recording, task, features, forecast) for number, recording in enumerate(recordings)]
        used = [part for part in parts if len(part.features)]
        if not used:
            raise UserError(f"recordings too short in {split}")
        if len(used) < len(parts):
            print(f"warning: skipped {len(parts) - len(used)} short recordings in {split}", file=sys.stderr)
        tables[split] = Table(
            np.concatenate([part.features for part in used]),
            np.concatenate([part.targets for part in used]),
            used[0].shape,
            np.concatenate([part.source for part in used]),
        )
    for label, name in enumerate(dataset.classes):
        if label not in tables["train"].targets:
            raise UserError(f"no train rows for {name}")
    return tables


def _build_rows(number: int, recording: Recording, task: str, features: str | RawWindow, forecast: Forecast | None) -> Table:
    samples = recording.samples
    if task == "classification":
        if isinstance(features, RawWindow):
            rows = _windows(samples, features)
        else:
            rows = TimeSeriesFeatures(PRESETS[features]).extract(samples)
        targets = np.full(len(rows), recording.label)
    elif task == "regression":      # the mean of the last column over the window
        rows = _windows(samples[:, :-1], features)
        targets = _windows(samples[:, -1:], features).mean(axis=1).astype(np.float32)
    else:                           # the values right after the window
        end = max(len(samples) - forecast.horizon, 0)
        rows = _windows(samples[:end], features)
        future = samples[features.frame_size:, forecast.target]
        targets = _windows(future[:, None], RawWindow(forecast.horizon), features.step).astype(np.float32)
    source = np.column_stack([np.full(len(rows), number), _newest_frames(len(rows), features)])
    return Table(rows.astype(np.float32), targets, _shape(features, rows.shape[1]), source)


def _newest_frames(rows: int, features: str | RawWindow) -> np.ndarray:
    """Where the newest frame of every row of a recording starts. A raw window is a single frame."""
    if isinstance(features, RawWindow):
        return np.arange(rows) * features.step
    return (np.arange(rows) + PRESETS[features]["num_frame_concat"] - 1) * PRESETS[features]["frame_size"]


def _shape(features: str | RawWindow, columns: int) -> tuple[int, int, int]:
    if isinstance(features, RawWindow):
        frames, values = features.frame_size, 1
    elif "RAW_FE" in PRESETS[features]["transforms"]:
        frames, values = PRESETS[features]["frame_size"], 1
    else:
        frames, values = PRESETS[features]["num_frame_concat"], PRESETS[features]["feature_size_per_frame"]
    return columns // (frames * values), frames, values


def _windows(samples: np.ndarray, window: RawWindow, step: int | None = None) -> np.ndarray:
    """[samples, columns] -> [windows, columns * frame_size]"""
    columns = samples.shape[1]
    if len(samples) < window.frame_size:
        return np.empty((0, columns * window.frame_size))
    windows = sliding_window_view(samples, window.frame_size, axis=0)[::step or window.step]
    return windows.reshape(len(windows), -1)


class TimeSeriesFeatures:
    def __init__(self, preset: dict) -> None:
        for name, value in preset.items():
            setattr(self, name, value)
        if "BINNING" in self.transforms:
            self.bin_size = self.frame_size // 2 // self.feature_size_per_frame // self.analysis_bandwidth

    def extract(self, samples: np.ndarray) -> np.ndarray:
        """[samples, columns] -> [rows, columns * num_frame_concat * feature_size_per_frame]"""
        number_of_frames = len(samples) // self.frame_size
        rows = range(self.num_frame_concat - 1, number_of_frames)
        columns, width = samples.shape[1], self.num_frame_concat * self.feature_size_per_frame
        features = np.empty((len(rows), columns, width))
        for ax, signal in enumerate(samples.T if rows else ()):
            frames = signal[:number_of_frames * self.frame_size].reshape(number_of_frames, self.frame_size)
            features_of_frame_per_ax = [self._apply_feature_transforms(frame) for frame in frames]
            for row, index_frame in enumerate(rows):
                _, features[row, ax] = self._transform_concatenation(features_of_frame_per_ax, index_frame)
        return features.reshape(len(rows), columns * width)

    # Copied from TensorLab

    def _transform_raw(self, wave_frame):
        result_wave = wave_frame
        mean_of_wave = np.sum(result_wave) / len(result_wave)
        if self.dc_remove:
            result_wave = result_wave - mean_of_wave
        return wave_frame, result_wave

    def _transform_windowing(self, wave_frame):
        result_wave = wave_frame * np.hanning(self.frame_size)
        return wave_frame, result_wave

    def _transform_fft(self, wave_frame):
        result_wave = np.fft.fft(wave_frame)
        return wave_frame, result_wave

    def _transform_binning(self, wave_frame):
        result_wave = np.empty((self.feature_size_per_frame))
        bin_size = self.bin_size
        bin_offset = self.min_bin if self.min_bin else 0

        for idx in range(self.feature_size_per_frame):
            idx1 = bin_offset + (idx) * bin_size
            sum_of_bin = np.sum(wave_frame[idx1:idx1 + bin_size])
            result_wave[idx] = sum_of_bin
            result_wave[idx] /= bin_size if self.normalize_bin else 1
        return wave_frame, result_wave

    def _transform_concatenation(self, features_of_frame_per_ax, index_frame):
        result_wave = np.array(features_of_frame_per_ax[index_frame - self.num_frame_concat + 1: index_frame + 1]).flatten()
        return features_of_frame_per_ax, result_wave

    def _transform_pos_half_fft(self, wave_frame):
        """Takes the DC + min_bin samples of the fft."""
        idx = self.frame_size // 2
        idx += self.min_bin if self.min_bin else 1
        result_wave = wave_frame[:idx]
        return wave_frame, result_wave

    def _transform_absolute(self, wave_frame):
        """Converts the complex value to real values."""
        result_wave = abs(wave_frame)
        return wave_frame, result_wave

    def _transform_normalize(self, wave_frame):
        result_wave = wave_frame / self.frame_size
        return wave_frame, result_wave

    def _transform_log(self, wave_frame):
        if self.log_base == 'e':
            result_wave = self.log_mul * np.log(self.log_threshold + wave_frame)
        else:
            base = float(self.log_base)
            result_wave = self.log_mul * np.log(self.log_threshold + wave_frame) / np.log(base)
        return wave_frame, result_wave

    def _apply_feature_transforms(self, wave_frame):
        """Apply all feature extraction transforms to a wave frame."""
        if 'WINDOWING' in self.transforms:
            _, wave_frame = self._transform_windowing(wave_frame)
        if 'RAW_FE' in self.transforms:
            _, wave_frame = self._transform_raw(wave_frame)
        if 'FFT_FE' in self.transforms:
            _, wave_frame = self._transform_fft(wave_frame)
        if 'NORMALIZE' in self.transforms:
            _, wave_frame = self._transform_normalize(wave_frame)
        if 'FFT_POS_HALF' in self.transforms:
            _, wave_frame = self._transform_pos_half_fft(wave_frame)
        if 'ABS' in self.transforms:
            _, wave_frame = self._transform_absolute(wave_frame)
        if 'DC_REMOVE' in self.transforms:
            wave_frame = wave_frame[1:]
        if 'BINNING' in self.transforms:
            _, wave_frame = self._transform_binning(wave_frame)
        if 'LOG_DB' in self.transforms:
            _, wave_frame = self._transform_log(wave_frame)
        return wave_frame
