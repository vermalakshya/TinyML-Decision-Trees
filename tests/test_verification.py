"""The build with TI's compiler. Most tests use a stand-in for it; the last ones run if TI's compiler is installed."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from mcutrees import UserError
from mcutrees.firmware import verification
from mcutrees.firmware.verification import DEVICE, Memory, format_size, verify
from mcutrees.models.tree_model import FrameView
from test_model_code import COMPILER, MODELS, NO_COMPILER, write
from test_training import SETTINGS, make_table

FOLDERS = yaml.safe_load(DEVICE.read_text(encoding="utf-8"))["compiler_folders"]
MODEL = SimpleNamespace(shape=(3, 8, 16), base=[0], view=None)


@pytest.fixture
def build(tmp_path, monkeypatch):
    """Run verify() with a compiler that reports these sizes."""
    def run(text=1000, data=0, bss=0, stack="model.c:9:predict\t40\tstatic\n", symbols="", error="", model=MODEL):
        def compiler(command, **_):
            if "-o" in command:
                Path(command[-1]).with_suffix(".su").write_text(stack, encoding="utf-8")
            sizes = f"   text    data     bss     dec     hex filename\n   {text}      {data}      {bss}    0    0 model.o\n"
            return SimpleNamespace(returncode=int(bool(error)), stdout=symbols if "-S" in command else sizes, stderr=error)

        monkeypatch.setattr(verification, "_find_compiler", lambda folders: Path("bin/tiarmclang"))
        monkeypatch.setattr(subprocess, "run", compiler)
        return verify(tmp_path / "model.c", model)
    return run


def test_sizes(build):
    assert build(text=5000, data=8, bss=4) == Memory(flash=5008, ram=12, stack=40, input=3 * 8 * 16 * 4)


def test_live_function_is_counted_separately(build):
    memory = build(text=5000, symbols="00000000 00000040 T predict\n00000000 00000074 T predict_live\n         U memset\n")
    assert (memory.flash, memory.live) == (5000 - 0x74, 0x74)


def test_stack_of_the_worst_call(build):
    usage = "C:/x/model.c:1:predict\t40\tstatic\nC:/x/model.c:2:predict_live\t56\tstatic\nC:/x/model.c:3:add_scores\t144\tstatic\n"
    assert build(stack=usage).stack == 56 + 144


@pytest.mark.parametrize("sizes, message", [
    ({"text": 256 * 1024 + 1}, "the model needs 256.0 KB of flash, AM13E230x has 256 KB"),
    ({"bss": 97 * 1024}, "the model needs 98.5 KB of ram, AM13E230x has 96 KB"),
])
def test_model_that_does_not_fit(build, sizes, message):
    with pytest.raises(UserError, match=message):
        build(**sizes)


def test_model_that_does_not_build(build):
    with pytest.raises(UserError, match="^model.c:3:1: error: unknown type$"):
        build(error="In file included from x:\nmodel.c:3:1: error: unknown type\n1 error generated.\n")


def test_without_the_compiler(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(verification, "_find_compiler", lambda folders: None)
    assert verify(tmp_path / "model.c", MODEL) is None
    assert capsys.readouterr().err == "warning: tiarmclang not found, so the model was not built\n"


def test_newest_compiler_is_used(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("PATHEXT", ".EXE")
    for version in ("4.0.10", "10.1.0", "5.1.1"):
        folder = tmp_path / f"ti-cgt-armllvm_{version}.LTS" / "bin"
        folder.mkdir(parents=True)
        for name in ("tiarmclang", "tiarmclang.exe"):
            (folder / name).touch(mode=0o755)
    found = verification._find_compiler([f"{tmp_path.as_posix()}/ti-cgt-armllvm_*/bin", f"{tmp_path.as_posix()}/nowhere"])
    assert found.parents[1].name == "ti-cgt-armllvm_10.1.0.LTS"


@pytest.mark.parametrize("size, text", [(0, "0 B"), (1023, "1023 B"), (1024, "1.0 KB"), (5427, "5.3 KB")])
def test_format_size(size, text):
    assert format_size(size) == text


@pytest.mark.parametrize("train, task, classes", MODELS[-2:])
def test_ram_of_the_live_function(build, train, task, classes, tmp_path):
    if COMPILER is None:
        pytest.skip(NO_COMPILER)
    model = train(make_table(task, classes), SETTINGS)
    assert isinstance(model.view, FrameView)
    write(tmp_path, model)
    check = tmp_path / "check.c"
    ram = 4 * model.view.positions * len(model.base) + 8
    check.write_text(f'#include "model.h"\ntypedef char same[sizeof(model_live_t) == {ram} ? 1 : -1];\n', encoding="utf-8")
    subprocess.run([COMPILER, "-c", check, "-o", tmp_path / "check.o"], check=True)
    assert build(model=model).ram == ram


@pytest.mark.skipif(verification._find_compiler(FOLDERS) is None, reason="needs TI's compiler")
@pytest.mark.parametrize("train, task, classes", MODELS)
def test_ti_compiler_builds_every_model(train, task, classes, tmp_path):
    model = train(make_table(task, classes), SETTINGS)
    write(tmp_path, model)
    memory = verify(tmp_path / "model.c", model)
    assert 0 < memory.flash < 64 * 1024 and memory.stack < 1024
    assert (memory.live > 0) == (model.view is not None)
