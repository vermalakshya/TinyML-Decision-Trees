"""The whole command, from an experiment file to the files in out/."""

import numpy as np
import pytest
import yaml

from mcutrees import UserError
from mcutrees.firmware.verification import Memory
from mcutrees.main import main
from mcutrees.models.tree_model import TreeModel

REGRESSION = {
    "name": "pump", "task": "regression", "features": {"frame_size": 4}, "models": ["decision_tree"], "tuning": False,
}
FORECASTING = {**REGRESSION, "task": "forecasting", "forecast": {"target": 1, "horizon": 2}}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run an experiment on three files with two columns, in an empty folder."""
    def write_and_run(settings):
        rng = np.random.default_rng(0)
        for number in range(3):
            samples = rng.normal(size=(200, 2)).cumsum(axis=0)
            np.savetxt(tmp_path / f"{number}.csv", samples, delimiter=",", header="x,y", comments="")
        path = tmp_path / "experiment.yaml"
        path.write_text(yaml.safe_dump({**settings, "dataset": str(tmp_path)}), encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        return main([str(path)])
    return write_and_run


def test_command_shows_the_tables(run, capsys):
    assert run(REGRESSION) == 0
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    start = lines.index(["split", "files", "samples", "rows", "features"])
    assert lines[start + 1:start + 4] == [
        ["train", "1", "200", "50", "4"], ["val", "1", "200", "50", "4"], ["test", "1", "200", "50", "4"],
    ]


@pytest.mark.parametrize("settings", [REGRESSION, FORECASTING])
def test_command_writes_the_results(run, tmp_path, settings):
    assert run(settings) == 0
    folder = tmp_path / "out" / "pump" / "decision_tree"
    assert sorted(file.name for file in folder.iterdir()) == ["firmware", "model.json", "report.md"]
    assert sorted(file.name for file in (folder / "firmware").iterdir()) == [
        "model.c", "model.h", "test_vector.c", "user_input_config.h",
    ]
    assert TreeModel.load(folder / "model.json").task == settings["task"]


def test_every_model_type_gets_its_own_folder(run, tmp_path):
    assert run({**REGRESSION, "models": ["decision_tree", "boosting"]}) == 0
    folder = tmp_path / "out" / "pump"
    assert sorted(file.name for file in folder.iterdir()) == ["boosting", "decision_tree"]
    for model_type in ("boosting", "decision_tree"):
        assert TreeModel.load(folder / model_type / "model.json").type == model_type
        assert (folder / model_type / "report.md").read_text(encoding="utf-8").startswith(f"# Test report: pump, {model_type}\n")
        assert (folder / model_type / "firmware" / "model.c").is_file()


def test_a_model_that_does_not_fit_does_not_stop_the_others(run, tmp_path, capsys, monkeypatch):
    def verify(code, model):
        if model.type == "decision_tree":
            raise UserError("the model needs 600.0 KB of flash, AM13E23019 has 512 KB")
    monkeypatch.setattr("mcutrees.main.verify", verify)
    assert run({**REGRESSION, "models": ["decision_tree", "boosting"]}) == 1
    assert "error: decision_tree: the model needs 600.0 KB of flash" in capsys.readouterr().err
    assert (tmp_path / "out" / "pump" / "boosting" / "firmware" / "model.c").is_file()


def test_old_c_files_do_not_stay_if_the_model_does_not_fit(run, tmp_path, capsys, monkeypatch):
    assert run(REGRESSION) == 0
    monkeypatch.setattr("mcutrees.firmware.model_code.MOST_INPUTS", 3)
    assert run(REGRESSION) == 1
    assert capsys.readouterr().err.endswith("error: decision_tree: more than 3 inputs do not fit in the firmware\n")
    assert list((tmp_path / "out" / "pump" / "decision_tree" / "firmware").iterdir()) == []


def test_report_shows_the_settings(run, tmp_path):
    assert run({**REGRESSION, "models": ["shared_boosting"], "frames_per_window": 2}) == 0
    assert """
## Settings

| rounds | depth | learning_rate | min_rows_per_leaf | frames_per_window |
| ------ | ----- | ------------- | ----------------- | ----------------- |
| 40     | 4     | 0.2           | 20                | 2                 |
""" in (tmp_path / "out" / "pump" / "shared_boosting" / "report.md").read_text(encoding="utf-8")


def test_report_shows_the_memory(run, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("mcutrees.main.verify", lambda code, model: Memory(flash=5427, ram=0, stack=40, input=16))
    assert run(REGRESSION) == 0
    assert capsys.readouterr().out.endswith("memory    flash 5.3 KB, ram 0 B, stack 40 B, input 16 B\n")
    assert (tmp_path / "out" / "pump" / "decision_tree" / "report.md").read_text(encoding="utf-8").endswith("""
## Memory

| Flash  | RAM | Stack | Input |
| ------ | --- | ----- | ----- |
| 5.3 KB | 0 B | 40 B  | 16 B  |
""")


def test_report_has_no_memory_section_without_the_compiler(run, tmp_path, monkeypatch):
    monkeypatch.setattr("mcutrees.main.verify", lambda code, model: None)
    assert run(REGRESSION) == 0
    assert "Memory" not in (tmp_path / "out" / "pump" / "decision_tree" / "report.md").read_text(encoding="utf-8")


def test_forecast_target_must_exist(run, capsys):
    assert run({**FORECASTING, "forecast": {"target": 5}}) == 1
    assert "error: invalid target '5', the dataset has 2 columns\n" in capsys.readouterr().err


def test_command_reports_errors_in_one_line(capsys):
    assert main(["nowhere.yaml"]) == 1
    assert capsys.readouterr().err == "error: cannot read nowhere.yaml\n"
