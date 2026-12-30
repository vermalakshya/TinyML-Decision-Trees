import numpy as np
import pytest

from mcutrees import UserError
from mcutrees.preprocessing.data_loader import SPLITS, load_dataset

RATIO = (0.6, 0.3, 0.1)
LISTS = {split: f"annotations/instances_{split}_list.txt" for split in SPLITS}


@pytest.fixture
def write(tmp_path):
    def write_files(files):
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return tmp_path
    return write_files


def recordings(count, folders=("off", "on"), text="1,2\n3,4\n"):
    return {f"{folder}/{number:02}.csv": text for folder in folders for number in range(count)}


def names(dataset):
    return {split: [recording.name for recording in members] for split, members in dataset.splits.items()}


# Splitting

def test_amongst_files_splits_every_class(write):
    dataset = load_dataset(write(recordings(10)), "classification", "amongst_files", RATIO)
    assert (dataset.classes, dataset.columns) == (("off", "on"), 2)
    for label in (0, 1):
        counts = [sum(recording.label == label for recording in dataset.splits[split]) for split in SPLITS]
        assert counts == [6, 3, 1]
    used = sum(names(dataset).values(), [])
    assert sorted(used) == sorted(recordings(10))


def test_amongst_files_repeats_the_same_split(write):
    folder = write(recordings(10))
    first, second = (load_dataset(folder, "classification", "amongst_files", RATIO) for _ in range(2))
    assert names(first) == names(second)


@pytest.mark.parametrize("ratio", [RATIO, (0.1, 0.1, 0.8), (0.1, 0.8, 0.1), (0.98, 0.01, 0.01)])
def test_three_files_reach_every_split(write, ratio):
    dataset = load_dataset(write(recordings(3)), "classification", "amongst_files", ratio)
    assert [len(dataset.splits[split]) for split in SPLITS] == [2, 2, 2]


def test_within_files_cuts_in_time_order(write):
    text = "".join(f"{row}\n" for row in range(100))
    folder = write({"off/a.csv": text, "on/a.csv": text})
    dataset = load_dataset(folder, "classification", "within_files", RATIO)
    for split, rows in zip(SPLITS, (range(0, 60), range(60, 90), range(90, 100))):
        assert [recording.name for recording in dataset.splits[split]] == ["off/a.csv", "on/a.csv"]
        assert dataset.splits[split][0].samples[:, 0].tolist() == list(rows)


def test_annotations(write):
    folder = write({
        **recordings(3),
        LISTS["train"]: "off/00.csv\non/00.csv\n",
        LISTS["val"]: "off\\01.csv\n\n",        # TensorLab writes \ on Windows
        LISTS["test"]: "on/02.csv",
    })
    dataset = load_dataset(folder, "classification", "annotations", None)
    assert names(dataset) == {"train": ["off/00.csv", "on/00.csv"], "val": ["off/01.csv"], "test": ["on/02.csv"]}
    assert dataset.classes == ("off", "on")


# Layouts

def test_tensorlab_classification_layout(write):
    files = {f"classes/{name}": text for name, text in recordings(3).items()}
    dataset = load_dataset(write(files), "classification", "amongst_files", RATIO)
    assert dataset.classes == ("off", "on")
    assert "off/00.csv" in sum(names(dataset).values(), [])


@pytest.mark.parametrize("task", ["regression", "forecasting"])
@pytest.mark.parametrize("layout", ["", "files/"])
def test_datasets_without_classes(write, task, layout):
    files = {f"{layout}{number}.csv": "1,2\n" for number in range(3)}
    dataset = load_dataset(write(files), task, "amongst_files", RATIO)
    assert dataset.classes == ()
    assert [len(dataset.splits[split]) for split in SPLITS] == [1, 1, 1]
    assert dataset.splits["train"][0].label is None


# Reading

@pytest.mark.parametrize("text", [
    "1,2\n3,4\n",
    "x,y\n1,2\n3,4\n",
    "\ufeffx,y\r\n1,2\r\n\r\n3,4\r\n",
    '"x","y"\n"1","2"\n"3","4"\n',
    "Time (s),x,y\n0,1,2\n1,3,4\n",
    "x,timestamp,y\n1,2026-12-27 00:23,2\n3,2026-12-27 00:24,4\n",
])
def test_csv_variants(write, text):
    folder = write({f"{number}.csv": text for number in range(3)})
    dataset = load_dataset(folder, "forecasting", "amongst_files", RATIO)
    np.testing.assert_array_equal(dataset.splits["train"][0].samples, [[1, 2], [3, 4]])


def test_other_files_give_a_warning(write, capsys):
    folder = write({**recordings(3), "off/notes.txt": "hello"})
    load_dataset(folder, "classification", "amongst_files", RATIO)
    assert capsys.readouterr().err == f"warning: only .csv files used in {(folder / 'off').as_posix()}\n"


# Mistakes

@pytest.mark.parametrize("text, message", [
    ("", "no data in bad.csv"),
    ("x,y\n", "no data in bad.csv"),
    ("time\n1\n", "no signal columns in bad.csv"),
    (",x\n0,1\n", "unnamed column in bad.csv"),
    ("x,y\n1,2\n3,oops\n", "invalid data in bad.csv, line 3"),
    ("1,2\n\n3,\n", "invalid data in bad.csv, line 3"),
    ("1,2\n3,4,5\n", "invalid data in bad.csv, line 2"),
    ("1,2\n3\n", "invalid data in bad.csv, line 2"),
    ("1,2\nnan,4\n", "invalid data in bad.csv, line 2"),
    ("1,2\n3,inf\n", "invalid data in bad.csv, line 2"),
    ("1;2\n3;4\n", "invalid data in bad.csv, line 2"),
    ("1,2,3\n", "3 columns in bad.csv, expected 2"),
])
def test_broken_recordings(write, text, message):
    folder = write({
        "a.csv": "1,2\n", "b.csv": "1,2\n", "bad.csv": text,
        LISTS["train"]: "a.csv", LISTS["val"]: "b.csv", LISTS["test"]: "bad.csv",
    })
    with pytest.raises(UserError) as error:
        load_dataset(folder, "regression", "annotations", None)
    assert str(error.value) == message


@pytest.mark.parametrize("files, task, split, message", [
    ({}, "classification", "amongst_files", "fewer than 2 classes in {folder}"),
    (recordings(3, ["off"]), "classification", "amongst_files", "fewer than 2 classes in {folder}"),
    ({"a.xlsx": ""}, "regression", "amongst_files", "no .csv files in {folder}"),
    (recordings(2), "classification", "amongst_files", "too few files in {folder}/off, use within_files"),
    (recordings(1), "classification", "within_files", "too few rows in off/00.csv"),
    ({"a.csv": "1\n2\n3\n"}, "regression", "within_files", "regression needs a signal and a target column"),
])
def test_unusable_datasets(write, tmp_path, files, task, split, message):
    write(files)
    with pytest.raises(UserError) as error:
        load_dataset(tmp_path, task, split, RATIO)
    assert str(error.value) == message.format(folder=tmp_path.as_posix())


def test_missing_dataset(tmp_path):
    with pytest.raises(UserError, match="missing dataset .*/nowhere"):
        load_dataset(tmp_path / "nowhere", "regression", "amongst_files", RATIO)


@pytest.mark.parametrize("split, text, message", [
    ("val", None, "missing instances_val_list.txt"),
    ("val", "\n", "empty instances_val_list.txt"),
    ("val", "off/09.csv", "missing recording off/09.csv"),
    ("test", "off/00.csv", "off/00.csv listed twice"),
    ("train", "off/00.csv", "no train files for on"),
])
def test_annotation_mistakes(write, tmp_path, split, text, message):
    lists = {"train": "off/00.csv\non/00.csv", "val": "off/01.csv", "test": "on/02.csv", split: text}
    write({**recordings(3), **{LISTS[name]: lines for name, lines in lists.items() if lines is not None}})
    with pytest.raises(UserError) as error:
        load_dataset(tmp_path, "classification", "annotations", None)
    assert str(error.value) == message


# Warnings

def test_unused_lists_warn(write, capsys):
    folder = write(recordings(3) | {LISTS["train"]: "off/00.csv"})
    load_dataset(folder, "classification", "amongst_files", RATIO)
    assert capsys.readouterr().err == "warning: annotations folder ignored, split is amongst_files\n"


def test_unlisted_recordings_warn(write, capsys):
    lists = {LISTS[split]: f"off/0{number}.csv\non/0{number}.csv" for number, split in enumerate(SPLITS)}
    load_dataset(write(recordings(4) | lists), "classification", "annotations", None)
    assert capsys.readouterr().err == "warning: 2 recordings ignored, not in the lists\n"


def test_subfolders_warn(write, capsys):
    folder = write(recordings(3) | {"off/more/03.csv": "1,2\n"})
    load_dataset(folder, "classification", "amongst_files", RATIO)
    assert capsys.readouterr().err == f"warning: subfolders ignored in {folder.as_posix()}/off\n"


def test_regression_files_next_to_the_lists_do_not_warn(write, capsys):
    lists = {LISTS[split]: f"0{number}.csv" for number, split in enumerate(SPLITS)}
    load_dataset(write(recordings(3, folders=(".",)) | lists), "regression", "annotations", None)
    assert capsys.readouterr().err == ""
