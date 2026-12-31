# TinyML Decision Trees

Train tree models on sensor data and run them on TI microcontrollers, starting with the AM13E230x.

You describe the training in a small YAML file. The tool reads your recordings, trains the models and writes each of them as
C code for a Code Composer Studio (CCS) project.

```
recordings (.csv)  ->  features  ->  tree models  ->  C code  ->  your CCS project
```

- **Tasks:** classification, regression, forecasting
- **Models:** decision tree, gradient boosting, and shared boosting, which finds a pattern anywhere in the window. Both forms
  of boosting also have a compressed version for classification, which needs less flash
- **Features:** the presets of the AM13 SDK, or raw samples

## Contents

1. [Install](#1-install)
2. [Quick start](#2-quick-start)
3. [Prepare your data](#3-prepare-your-data)
4. [The experiment file](#4-the-experiment-file)
5. [Results](#5-results)
6. [Add the model to a CCS project](#6-add-the-model-to-a-ccs-project)
7. [Use the model in your own firmware](#7-use-the-model-in-your-own-firmware)
8. [Problems and solutions](#8-problems-and-solutions)

## 1. Install

You need Python 3.10 or newer. In the folder of this repository:

```
pip install -e .
```

This installs the libraries that the tool needs. You run the tool with `run.py` from this folder.

**TI's compiler (optional).** With CCS installed, every run also builds the model and reports the memory it needs on the chip.
The compiler is found by itself if `tiarmclang` is in your `PATH`, or if CCS is in `C:\ti`, `D:\ti` or `~/ti`. Only if it is
somewhere else, add its `bin` folder to `compiler_folders` in `devices/am13e230x.yaml`.

## 2. Quick start

This example finds six conditions of a motor bearing from its vibration, with TI's dataset `motor_fault_classification_dsk`
from TensorLab.

1. Copy the dataset to `data/motor_fault_classification_dsk`.
2. Save this as `experiments/motor_fault.yaml`:

   ```yaml
   name: motor_fault
   task: classification
   dataset: data/motor_fault_classification_dsk
   features: Generic_256Input_FFTBIN_16Feature_8Frame
   split: annotations
   models: [boosting, shared_compressed_classification]
   tuning: false
   ```

3. Run it from the repository folder:

   ```
   python run.py experiments/motor_fault.yaml
   ```

The results and the C code are in `out/motor_fault/`.

## 3. Prepare your data

A recording is a `.csv` file with one column per signal and one line per sample:

```
Time,Vibx,Viby,Vibz
0,-2753,-558,312
1,-2698,-571,305
```

The header is optional. Columns with "time" in their name are left out. All recordings need the same columns in the same order.

| Task | The model gives | Files | The answer to learn |
| --- | --- | --- | --- |
| `classification` | A class | `data/<dataset>/<class>/*.csv` | The folder name |
| `regression` | A number | `data/<dataset>/*.csv` | The last column |
| `forecasting` | The next values of a signal | `data/<dataset>/*.csv` | The column you choose |

TensorLab datasets, with a `classes/` or `files/` folder, work as they are.

### Train, validation and test

Models learn from **train**, the best settings are chosen on **validation**, and the final scores come from **test**.

| `split` | How the data is divided |
| --- | --- |
| `amongst_files` | Whole files go to one part. Every class needs at least 3 files. This is the default |
| `within_files` | Every file is cut in time order. For classes with only one or two files |
| `annotations` | You list the files of each part. TensorLab datasets come with these lists |

The lists are `instances_train_list.txt`, `instances_val_list.txt` and `instances_test_list.txt` in
`data/<dataset>/annotations/`, with one recording per line, such as `damaged/recording_01.csv`.

Keep recordings of the same machine and day in one part if you can. Otherwise the scores look better than they will be on a
new machine.

## 4. The experiment file

Copy `experiments/example.yaml` and change it.

| Setting | Value |
| --- | --- |
| `name` | **Needed.** Name of the results folder: letters, digits and `_`, starting with a letter |
| `task` | **Needed.** `classification`, `regression` or `forecasting` |
| `dataset` | **Needed.** Path to the dataset |
| `features` | **Needed.** A preset or raw windows, see [Features](#features) |
| `models` | **Needed.** A list of [model types](#models) |
| `forecast` | Forecasting only: `{target: 0, horizon: 2}` predicts the next 2 values of column 0, counted without time columns |
| `split` | `amongst_files` (default), `within_files` or `annotations` |
| `ratio` | Shares of train, validation and test, default `[0.6, 0.3, 0.1]`. Not used with `annotations` |
| `tuning` | `true` (default) or `false`, see [Tuning](#tuning) |
| `trials` | Settings tried per model type when tuning, default 25 |
| `settings` | Your own model settings, only with `tuning: false` |
| `frames_per_window` | Shared models with raw windows only: every window is cut into this many frames, default 8. More frames can give better scores, but the model runs slower |
| `metric` | Score that chooses the best settings. Classification: `f1_macro` (default), `accuracy`. Regression: `rmse` (default), `mae`. Forecasting: `rmse` (default), `mae`, `smape` |

### Features

The model sees short pieces of a recording, turned into a list of numbers.

**Presets** (classification only). `Generic_256Input_FFTBIN_16Feature_8Frame` takes 256 samples of a signal (a frame),
calculates the strength of its frequencies (FFT), sums them into 16 numbers, and joins the numbers of 8 frames.

| Presets | Use |
| --- | --- |
| `Generic_<size>Input_FFTBIN_<n>Feature_8Frame` | A good start for most signals |
| `Generic_<size>Input_FFT_<n>Feature_1Frame` | Every frequency of one frame |
| `Generic_<size>Input_RAW_<size>Feature_1Frame` | The samples themselves, minus their mean |
| `FFT1024Input_...` | Arcs in DC cables |

All names are in [`presets.yaml`](src/mcutrees/features/presets.yaml). On the chip, the SDK calculates the same features.

**Raw windows** (every task): `features: {frame_size: 128, stride_size: 0.25}` takes 128 samples, and starts a new window
every 0.25 x 128 = 32 samples. The shared models cut the window into `frames_per_window` frames that do not overlap, here 8
frames of 16 samples. For regression, the answer of a window is the mean of the last column over it.

### Models

| Model | How it works | Use |
| --- | --- | --- |
| `decision_tree` | One tree | Smallest and fastest, often less accurate |
| `boosting` | Many small trees, each correcting the ones before | A good start for every task |
| `compressed_classification` | One tree per round for all classes | Classification with 3 or more classes |
| `shared_boosting` | Like `boosting`, and the same trees run on every frame | Classification or regression with several frames or raw windows |
| `shared_compressed_classification` | Like `compressed_classification`, and the same trees run on every frame | Classification with 3 or more classes and several frames or raw windows |

List several to compare them. Each gets its own folder.

### Tuning

With `tuning: true`, every model type is trained `trials` times with random settings. Among the models that score nearly as
well as the best one (within 0.003, or 2% for errors), the smallest is kept. Start with `tuning: false`.

With `tuning: false`, these defaults are used. Change them with `settings`, such as `settings: {rounds: 50, depth: 5}`:

| Setting | `decision_tree` | `boosting` | `compressed_classification` | `shared_boosting`, `shared_compressed_classification` |
| --- | --- | --- | --- | --- |
| `rounds` | | 40 | 60 | 40 |
| `depth` | 8 | 4 | 5 | 4 |
| `leaves_per_tree` | | 16 | 16 | |
| `learning_rate` | | 0.2 | 0.3 | 0.2 |
| `min_rows_per_leaf` | 5 | 5 | 5 | 20 |

More `rounds` and `depth` give a larger, slower and often more accurate model.

### Regression and forecasting

```yaml
name: torque                          # the torque of a motor
task: regression
dataset: data/torque_measurement
features: {frame_size: 128, stride_size: 0.25}
split: annotations
models: [decision_tree, boosting]
tuning: false
```

```yaml
name: indoor_temperature              # the next value of column 2
task: forecasting
dataset: data/hvac_indoor_temp_forecast
features: {frame_size: 5, stride_size: 0.2}
forecast: {target: 2, horizon: 1}
split: annotations
models: [decision_tree, boosting]
tuning: false
```

## 5. Results

Every model type has its own folder, `out/<name>/<model>/`. A new run replaces it.

| File | Content |
| --- | --- |
| `report.md` | Scores on the test part, the settings of the model, and the memory on the chip |
| `model.json` | The trained model |
| `firmware/` | The four C files |

Classification reports accuracy, F1 score and a confusion matrix. Regression and forecasting report the error of the model next
to that of a simple guess (the mean, or the last value). A model that is not clearly better has learned nothing useful.

With TI's compiler, the report also has:

| Size | Meaning |
| --- | --- |
| Flash | Code and tables of the model, without the SDK's feature extraction |
| RAM | What the model keeps between two calls: nothing |
| Stack | The most that one call uses |
| Input | The array passed to `predict()` |

The limits in `devices/am13e230x.yaml` are those of the AM13E23019. Change them for a smaller AM13E230x.

## 6. Add the model to a CCS project

| File in `firmware/` | Content |
| --- | --- |
| `model.h`, `model.c` | The model, with the function `predict()` |
| `user_input_config.h` | Settings of the SDK's feature extraction |
| `test_vector.c` | Four test inputs with their expected outputs |

The files go into an AI example of the AM13E2x SDK. These steps were checked with SDK 26.02.00.06 and CCS 21.0.1.

**Step 1: import an example.** Import `<SDK>/examples/ai/<example>/am13e230x_lp/m33_nortos/ti_arm_clang/example.projectspec`.
Use the example of your dataset if there is one, such as `motor_fault`. Otherwise use `generic_timeseries_classification`,
`generic_timeseries_regression` or `generic_timeseries_forecasting`. Select the **Release** configuration.

**Step 2: copy the four files** next to `main.c`, replacing `user_input_config.h` and `test_vector.c`.

**Step 3: empty `artifacts/tvmgen_default.h`.** Delete its content and keep the empty file. Otherwise some examples wait
forever for the neural network accelerator.

**Step 4: change `main.c`.**

- Add `#include "model.h"` below the other includes.
- Delete these two lines:

  ```c
  struct tvmgen_default_inputs  inputs  = {(void *)&App_Ai_ModelInput};
  struct tvmgen_default_outputs outputs = {(void *)&App_Ai_ModelOutput};
  ```

- Replace `tvmgen_default_run(&inputs, &outputs);` with `predict(App_Ai_ModelInput, App_Ai_ModelOutput);`
- For classification with your own dataset, write your class names in `App_Ai_ClassDetected`, in the order of the list in
  `model.h`.

**Classification** is simpler, because `predict()` returns the number of the class:

- Replace `tvmgen_default_run(&inputs, &outputs);` with `classDetected = predict(App_Ai_ModelInput);`
- Delete the lines from `// Compare the output of the model` to the end of the `for` loop that finds the class, and the
  variable `possibleClass`. Keep the line with `Class detected`.

**Step 5: check the output exactly.** The example accepts an error of up to 1.0. For classification, add this above the
line with `Class detected`. Do not skip it: without it, the build stops with `unused variable 'error'`. Both numbers must
be 0:

```c
int featureErrors = FE_compareModelInput(model_test_input, App_Ai_ModelInput);
error = predict(model_test_input) != golden_output[0];
LOG("Features more than 1 off: %d, wrong class: %d\n", featureErrors, error);
```

For all other models, add this below `Golden vectors matched`. Both numbers must be 0:

```c
int featureErrors = FE_compareModelInput(model_test_input, App_Ai_ModelInput);
int outputErrors  = 0;
predict(model_test_input, App_Ai_ModelOutput);
for (int i = 0; i < FE_NN_OUT_SIZE; i++)
{
    outputErrors += App_Ai_ModelOutput[i] != golden_output[i];
}
LOG("Features more than 1 off: %d, outputs not equal: %d\n", featureErrors, outputErrors);
```

**Step 6: build, run and measure.** The CCS Console shows the class detected, the cycles of the feature extraction
(`FE cycles per iteration`) and of `predict()` (`Inference cycles per iteration`).

`test_vector.c` has four sets, and set 0 is active. To use another, comment out set 0 and uncomment the other. Set 0 needs the
most questions, so use it for worst-case cycles.

## 7. Use the model in your own firmware

The input must have the same sampling rate, units and signal order as the training files.

**With a preset**, pass the samples of each new frame to the SDK's feature extraction (all samples of signal 1, then of
signal 2, and so on):

```c
#include "feature_extract.h"
#include "model.h"

static float samples[FE_VARIABLES * FE_FRAME_SIZE];     /* the newest frame, filled by your code */
static float scratch[FE_FRAME_SIZE * 4];
static float history[MODEL_INPUTS];                     /* starts at 0 */
static float features[MODEL_INPUTS];
static float output[MODEL_OUTPUTS];
static feature_extraction extraction;

void start(void)
{
    extraction.input_buffer   = samples;
    extraction.output_buffer  = features;
    extraction.scratch_buffer = scratch;
    extraction.history_buffer = history;
    FE_initFeatureExtract(&extraction);
}

/* Call this every time `samples` has a new frame. */
void on_new_frame(void)
{
    FE_runFeatureExtract(&extraction);
    predict(features, output);
}
```

For classification, leave out `output` and use `int number = predict(features);`

A preset that ends with `8Frame` needs 8 frames before the first answer is valid.

**With raw windows**, no feature extraction is needed: put the window into the input of `predict()`, all samples of signal 1
first, oldest first, then signal 2, and so on.

**The output:** for classification, `predict()` returns the number of the class, see the list in `model.h`. For
regression, `output` gets one number, and for forecasting the next values.

## 8. Problems and solutions

| Problem | What to do |
| --- | --- |
| `No module named ...` | Run `pip install -e .` with the same Python that runs `run.py` |
| `missing dataset ...` | Check `dataset`, and run the command from the repository folder |
| `too few files in ..., use within_files` | Set `split: within_files`, or add recordings |
| `recordings too short in ...` | Use a preset or window with fewer samples |
| `invalid data in ..., line ...` | That line has a missing, extra or non-numeric value |
| `missing recording ...` | A file in your annotation lists does not exist |
| `tiarmclang not found, so the model was not built` | Only a warning: the report has no memory table. See [Install](#1-install) |
| `the model needs ... of flash, ...` | Use fewer `rounds`, a smaller `depth`, or a compressed model type |
| Training takes very long | Set `tuning: false`, or use a larger `stride_size` |
| CCS: `call to undeclared function 'predict'` | Add `#include "model.h"` to `main.c` |
| CCS: `unused variable 'inputs'` | Delete the lines that declare `inputs` and `outputs` |
| CCS: `unused variable 'error'` | Add the lines of step 5 to `main.c` |
| The program never prints a result | Empty `artifacts/tvmgen_default.h` |
| Good test scores, bad answers on the device | Check sampling rate, units and order of the signals |

## Tests

```
pip install -e ".[dev]"
pytest
```
