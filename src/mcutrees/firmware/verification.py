"""Builds model.c with TI's compiler, and measures the memory it needs on the chip.

The chip, the compiler and its options are in devices/am13e230x.yaml. Only model.c is built, not a whole CCS project.
"""

import glob
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .. import UserError
from ..models.tree_model import TreeModel

DEVICE = Path(__file__).parents[3] / "devices" / "am13e230x.yaml"


@dataclass(frozen=True)
class Memory:
    """In bytes."""

    flash: int      # code and tables
    ram: int        # what stays between two calls
    stack: int      # most that one call uses
    input: int      # the array that the firmware passes in


def verify(code: Path, model: TreeModel, device_file: Path = DEVICE) -> Memory | None:
    """Build model.c and check that it fits on the chip. None without a compiler."""
    device = yaml.safe_load(device_file.read_text(encoding="utf-8"))
    compiler = _find_compiler(device["compiler_folders"])
    if compiler is None:
        print("warning: tiarmclang not found, so the model was not built", file=sys.stderr)
        return None
    memory = _measure(compiler, device["options"], code, model)
    _check_fit("flash", memory.flash, device)
    _check_fit("ram", memory.ram + memory.stack + memory.input, device)
    return memory


def format_size(size: int) -> str:
    return f"{size} B" if size < 1024 else f"{size / 1024:.1f} KB"


def _find_compiler(folders: list[str]) -> Path | None:
    if found := shutil.which("tiarmclang"):
        return Path(found)
    bins = [path for folder in folders for path in glob.glob(str(Path(folder).expanduser()))]
    tools = [Path(tool) for path in bins if (tool := shutil.which("tiarmclang", path=path))]
    return max(tools, key=_version, default=None)


def _version(tool: Path) -> list[int]:
    """[5, 1, 1] for .../ti-cgt-armllvm_5.1.1.LTS/bin/tiarmclang"""
    return [int(number) for number in re.findall(r"\d+", tool.parents[1].name)]


def _measure(compiler: Path, options: list[str], code: Path, model: TreeModel) -> Memory:
    with tempfile.TemporaryDirectory() as folder:
        built = Path(folder) / "model.o"
        _run(compiler, *options, "-fstack-usage", "-c", code, "-o", built)
        sizes = _run(compiler.with_name(f"tiarmsize{compiler.suffix}"), built).splitlines()[1]
        stack = _stack(built.with_suffix(".su").read_text(encoding="utf-8"))
    text, data, bss = map(int, sizes.split()[:3])
    return Memory(flash=text + data, ram=data + bss, stack=stack, input=int(np.prod(model.shape)) * 4)


def _run(*command: str | Path) -> str:
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    if result.returncode:
        lines = result.stderr.strip().splitlines() or [f"{Path(command[0]).name} failed"]
        raise UserError(next((line for line in lines if "error:" in line), lines[0]))
    return result.stdout


def _stack(usage: str) -> int:
    """The compiler lists the bytes of every function. predict() calls the others, so in the worst case they add up."""
    return sum(int(line.split("\t")[1]) for line in usage.splitlines())


def _check_fit(kind: str, needed: int, device: dict) -> None:
    if needed > device[kind] * 1024:
        raise UserError(f"the model needs {format_size(needed)} of {kind}, {device['name']} has {device[kind]} KB")
