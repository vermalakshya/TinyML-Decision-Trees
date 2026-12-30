"""Makes model.h and model.c: the trees as constant tables, and the function that walks them.

Decision trees and boosted trees have a template for every task, in templates/decision_tree and templates/boosting:

    nodes       threshold, input and next (8 bytes)
    leaves      the answer of a leaf, or what it adds to every sum
    roots       the first node of a tree

Compressed trees (templates/trees.c), one row per question, leaf or tree:

    questions   threshold, input and next (8 bytes)
    leaves      what a leaf adds to the scores, or its row in `patterns` if that is smaller
    patterns    the different rows of scores
    roots       the first question of a tree

In both, the left answer of a question is the next row, unless it is a leaf. `next` holds what is left to know: the row of
the first leaf below the question, or the rows to skip to the right answer if there is no leaf below it.

Shared trees (templates/shared_trees.c) are filled up until all of them are equally deep. The place of the next question
then follows from the place of the last one, and is not stored:

    questions   threshold and the two numbers to compare (4 bytes, or 6 if there are too many numbers for one byte)
    leaves      scores of 4 bits, or of 8 bits if there is only one score
    shifts      the scores of a tree are multiplied by 2**shift
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
import numpy as np

from .. import UserError
from ..experiment import Experiment
from ..features.timeseries import PRESETS
from ..models.tree_model import LIMIT, Tree, TreeModel

LEFT_IS_LEAF, RIGHT_IS_LEAF = 1, 2      # the two lowest bits of `input`; the input number is above them
MOST_INPUTS = 2**14
MOST_ROWS = 2**16                       # rows are counted in 16 bits; more would not fit in the flash either
NEVER_RIGHT = 2**15 - 1                 # no number of a shared tree is above this threshold


@dataclass
class TreeTables:
    nodes: list[tuple[str, int, int]] = field(default_factory=list)     # threshold as C code, input and next
    leaves: list = field(default_factory=list)      # classes, or rows of numbers
    roots: list[int] = field(default_factory=list)


@dataclass
class CompressedTables:
    base: list[int]             # the scores before the first tree
    questions: list[tuple[int, int, int]] = field(default_factory=list)
    leaves: list = field(default_factory=list)      # rows of scores, or row numbers of `patterns`
    patterns: list[list[int]] = field(default_factory=list)
    roots: list[int] = field(default_factory=list)


@dataclass
class SharedTables:
    base: list[int]
    numbers: int                # that a tree can see; one more is always 0, for questions about a single number
    depth: int
    questions: list[tuple[int, int, int]] = field(default_factory=list)
    leaves: list[int] = field(default_factory=list)
    shifts: list[int] = field(default_factory=list)


def returns_class(model: TreeModel) -> bool:
    """If predict() returns the class. All other models write their scores or values into `output`."""
    return model.type in ("decision_tree", "boosting") and model.task == "classification"


def make_model_code(model: TreeModel, classes: tuple[str, ...], experiment: Experiment) -> tuple[str, str]:
    """The text of model.h and model.c."""
    preset = experiment.features if isinstance(experiment.features, str) else None
    if model.type == "shared_boosting":
        code, tables = "shared_trees.c", make_shared_tables(model)
    elif model.type == "compressed_boosting":
        code, tables = "trees.c", make_compressed_tables(model)
    else:
        code, tables = f"{model.type}/{model.task}.c", make_tables(model)
    content = {
        "name": experiment.name,
        "model": model,
        "classes": classes,
        "preset": preset,
        "inputs": int(np.prod(model.shape)),
        "outputs": len(classes) or len(model.base),
        "returns_class": returns_class(model),
        "tables": tables,
        "scale": _float_text(2.0**-model.shift),
        "silence": _silence(preset),
        "limit": LIMIT,
    }
    return TEMPLATES.get_template("model.h").render(content), TEMPLATES.get_template(code).render(content)


def make_tables(model: TreeModel) -> TreeTables:
    """The tables of a decision tree or of boosted trees."""
    _check_inputs(model)
    tables = TreeTables()
    for tree in model.trees:
        rows, leaves = _rows(tree)
        tables.roots.append(len(tables.nodes))
        for node, number, after in rows:
            first_leaf = len(tables.leaves) if number % 4 else 0
            tables.nodes.append((_float_text(tree.threshold[node]), number, first_leaf + after))
        values = tree.value[leaves]
        tables.leaves += (values.argmax(axis=1) if model.type == "decision_tree" and returns_class(model) else values).tolist()
    return tables


def make_compressed_tables(model: TreeModel) -> CompressedTables:
    """The tables of compressed trees."""
    _check_inputs(model)
    tables = CompressedTables(_base_with_constant_trees(model))
    for tree in model.trees:
        if tree.questions:
            _add_tree(tables, tree)
    if max(len(tables.questions), len(tables.leaves)) > MOST_ROWS:
        raise UserError("the model is too large for the firmware")
    _use_patterns(tables)
    return tables


def make_shared_tables(model: TreeModel) -> SharedTables:
    """The tables of shared trees."""
    _check_inputs(model)
    view = model.view
    signals, _, values = model.shape
    trees = [tree for tree in model.trees if tree.questions]
    tables = SharedTables(
        base=_base_with_constant_trees(model),
        numbers=signals * len(range(0, view.frames, view.spacing)) * values,
        depth=max(map(_depth, trees), default=0),
    )
    pairs = np.where(view.questions < 0, tables.numbers, view.questions).tolist()
    for tree in trees:
        questions, leaves = _fill_up(tree, tables.depth)
        tables.questions += [(int(tree.threshold[node]), *pairs[tree.feature[node]]) if node >= 0 else (NEVER_RIGHT, 0, 0)
                             for node in questions]
        scores = tree.value[leaves].ravel()
        shift = _common_shift(scores)
        tables.shifts.append(shift)
        tables.leaves += (scores >> shift).tolist()
    return tables


def _check_inputs(model: TreeModel) -> None:
    if np.prod(model.shape) > MOST_INPUTS:
        raise UserError(f"more than {MOST_INPUTS} inputs do not fit in the firmware")


def _base_with_constant_trees(model: TreeModel) -> list[int]:
    """The scores before the first tree. A tree without a question always adds the same, so that is part of it."""
    base = model.base.astype(np.int64)
    times = model.view.positions if model.view else 1
    for tree in model.trees:
        if not tree.questions:
            base[slice(None) if tree.output is None else [tree.output]] += times * tree.value[0]
    return base.tolist()


def _add_tree(tables: CompressedTables, tree: Tree) -> None:
    rows, leaves = _rows(tree)
    tables.roots.append(len(tables.questions))
    for node, number, after in rows:
        first_leaf = len(tables.leaves) if number % 4 else 0
        tables.questions.append((_float_order(tree.threshold[node]), number, first_leaf + after))
    tables.leaves += tree.value[leaves].tolist()


def _rows(tree: Tree) -> tuple[list[tuple[int, int, int]], list[int]]:
    """The questions of a tree in the order of the C table, each with its `input` and `next`, and the leaves."""
    if not tree.questions:      # C needs at least one: it has the same leaf on both sides
        return [(0, LEFT_IS_LEAF + RIGHT_IS_LEAF, 0)], [0, 0]
    order = _left_first(tree)
    row = {node: number for number, node in enumerate(order)}
    rows, leaves = [], []
    for node in order:
        left, right = int(tree.left[node]), int(tree.right[node])
        ends = [child for child in (left, right) if tree.feature[child] < 0]
        flags = LEFT_IS_LEAF * (left in ends) + RIGHT_IS_LEAF * (right in ends)
        rows.append((node, int(tree.feature[node]) * 4 + flags, len(leaves) if ends else row[right] - row[node]))
        leaves += ends
    return rows, leaves


def _left_first(tree: Tree) -> list[int]:
    """The questions of a tree, each directly followed by all questions on its left side."""
    order, waiting = [], [0]
    while waiting:
        node = int(waiting.pop())
        if tree.feature[node] >= 0:
            order.append(node)
            waiting += [tree.right[node], tree.left[node]]
    return order


def _float_text(value: float) -> str:
    """The shortest C number that is exactly this float."""
    return f"{np.float32(value)!s}f"


def _float_order(value: np.float32) -> int:
    """The same as float_order() in trees.c: whole numbers in the same order as the floats."""
    bits = int(np.float32(value).view(np.int32))
    return bits if bits >= 0 else bits ^ 0x7FFFFFFF


def _use_patterns(tables: CompressedTables) -> None:
    """Leaves often have the same scores. Store every row of scores once, if that is smaller."""
    if not tables.leaves:
        return
    patterns, rows = np.unique(tables.leaves, axis=0, return_inverse=True)
    row_size = patterns.shape[1] * (2 if _c_type(patterns) == "int16_t" else 1)
    if len(patterns) <= 256 and len(rows) + len(patterns) * row_size < len(rows) * row_size:
        tables.patterns, tables.leaves = patterns.tolist(), rows.ravel().tolist()


def _depth(tree: Tree, node: int = 0) -> int:
    if tree.feature[node] < 0:
        return 0
    return 1 + max(_depth(tree, tree.left[node]), _depth(tree, tree.right[node]))


def _fill_up(tree: Tree, depth: int) -> tuple[list[int], list[int]]:
    """The questions of a tree level by level, and the leaves below them. Below a leaf come questions -1, then the same leaf."""
    questions, level = [], [0]
    for _ in range(depth):
        is_leaf = [tree.feature[node] < 0 for node in level]
        questions += [-1 if leaf else node for node, leaf in zip(level, is_leaf)]
        level = [child for node, leaf in zip(level, is_leaf)
                 for child in ((node, node) if leaf else (int(tree.left[node]), int(tree.right[node])))]
    return questions, level


def _common_shift(scores: np.ndarray) -> int:
    """How often all scores can be divided by 2."""
    bits = int(np.bitwise_or.reduce(np.abs(scores)))
    return (bits & -bits).bit_length() - 1 if bits else 0


def _silence(preset: str | None) -> float | None:
    """The feature of a silent signal, if the SDK gives minus infinity instead.

    Both take the log of 0 plus a tiny number. In some presets it is too tiny for the float32 of the SDK, and becomes 0.
    """
    settings = PRESETS.get(preset, {})
    if "LOG_DB" not in settings.get("transforms", ()) or np.float32(settings["log_threshold"]) > 0:
        return None
    base = math.e if settings["log_base"] == "e" else float(settings["log_base"])
    return float(np.float32(settings["log_mul"] * np.log(settings["log_threshold"]) / np.log(base)))


# Used in the templates

def _c_type(values: list) -> str:
    """The smallest type that holds all values."""
    low, high = np.min(values), np.max(values)
    return "int8_t" if -128 <= low and high <= 127 else "uint8_t" if 0 <= low and high <= 255 else "int16_t"


def _lines(items: list, per_line: int) -> str:
    """The items of a C table; lists become {1, 2, 3}."""
    cells = ["{" + ", ".join(map(str, item)) + "}" if isinstance(item, (list, tuple)) else str(item) for item in items]
    return "".join(f"    {', '.join(cells[start:start + per_line])},\n" for start in range(0, len(cells), per_line))


def _floats(values: np.ndarray) -> list[str]:
    """With as many digits as a float32 needs."""
    return [f"{value:.9g}" for value in values.tolist()]


def _four_bits(scores: list[int]) -> list[int]:
    """Two scores from -8 to 7 per byte, stored + 8, the first one in the lower half."""
    first, second = scores[::2], scores[1::2] + [0] * (len(scores) % 2)
    return [low + 8 + (high + 8) * 16 for low, high in zip(first, second)]


def _power(exponent: int) -> str:
    """2**exponent as an exact C number."""
    return f"0x1p{exponent}f"


def _exponents(scale: np.ndarray) -> list[int]:
    """Of numbers that are powers of two."""
    return (np.frexp(scale)[1] - 1).ravel().tolist()


TEMPLATES = jinja2.Environment(
    loader=jinja2.FileSystemLoader(Path(__file__).with_name("templates")),
    trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True, undefined=jinja2.StrictUndefined,
)
TEMPLATES.filters |= {
    "c_type": _c_type, "lines": _lines, "floats": _floats, "four_bits": _four_bits, "power": _power, "exponents": _exponents,
}
