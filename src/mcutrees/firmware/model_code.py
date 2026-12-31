"""Makes model.h and model.c: the trees as constant tables, and the function that walks them.

Each folder of templates has one file per task: decision_tree, boosting, and shared_boosting, whose trees run at several
positions of the window. Compressed classification has its own file in both boosting folders. The tables:

    nodes       threshold, input and next (8 bytes)
    leaves      the answer of a leaf, what it adds to every sum, or its group (compressed classification)
    groups      what the leaves of a group add to the scores (compressed classification)
    roots       the first node of a tree
"""

from dataclasses import dataclass, field
from pathlib import Path

import jinja2
import numpy as np

from .. import UserError
from ..experiment import Experiment
from ..models.tree_model import Tree, TreeModel

LEFT_IS_LEAF, RIGHT_IS_LEAF = 1, 2      # the two lowest bits of `input`; the input number is above them
MOST_INPUTS = 2**14
COMPRESSED = {                          # model types with groups, and their templates
    "compressed_classification": "boosting/compressed_classification.c",
    "shared_compressed_classification": "shared_boosting/compressed_classification.c",
}


@dataclass
class TreeTables:
    nodes: list[tuple[str, int, int]] = field(default_factory=list)     # threshold as C code, input and next
    leaves: list = field(default_factory=list)      # classes, or rows of numbers
    groups: list = field(default_factory=list)      # rows of scores, only for compressed classification
    roots: list[int] = field(default_factory=list)


def make_model_code(model: TreeModel, classes: tuple[str, ...], experiment: Experiment) -> tuple[str, str]:
    """The text of model.h and model.c."""
    preset = experiment.features if isinstance(experiment.features, str) else None
    content = {
        "name": experiment.name,
        "model": model,
        "classes": classes,
        "preset": preset,
        "inputs": int(np.prod(model.shape)),
        "outputs": len(classes) or len(model.base),
        "tables": make_tables(model),
        "scale": _float_text(2.0**-model.shift),
    }
    code = COMPRESSED.get(model.type, f"{model.type}/{model.task}.c")
    return tuple(TEMPLATES.get_template(template).render(content) for template in ("model.h", code))


def make_tables(model: TreeModel) -> TreeTables:
    if np.prod(model.shape) > MOST_INPUTS:
        raise UserError(f"more than {MOST_INPUTS} inputs do not fit in the firmware")
    tables = TreeTables()
    for tree in model.trees:
        rows, leaves = _rows(tree)
        tables.roots.append(len(tables.nodes))
        for node, number, after in rows:
            first_leaf = len(tables.leaves) if number % 4 else 0
            tables.nodes.append((_float_text(tree.threshold[node]), number, first_leaf + after))
        values = tree.value[leaves]
        if model.type == "decision_tree" and model.task == "classification":
            values = values.argmax(axis=1)
        tables.leaves += values.tolist()
    if model.type in COMPRESSED:
        groups, leaves = np.unique(tables.leaves, axis=0, return_inverse=True)
        tables.groups, tables.leaves = groups.tolist(), leaves.ravel().tolist()
    return tables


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


# Used in the templates

def _lines(items: list, per_line: int) -> str:
    """The items of a C table; lists become {1, 2, 3}."""
    cells = ["{" + ", ".join(map(str, item)) + "}" if isinstance(item, (list, tuple)) else str(item) for item in items]
    return "".join(f"    {', '.join(cells[start:start + per_line])},\n" for start in range(0, len(cells), per_line))


def _floats(values: np.ndarray) -> list[str]:
    """With as many digits as a float32 needs."""
    return [f"{value:.9g}" for value in values.tolist()]


TEMPLATES = jinja2.Environment(
    loader=jinja2.FileSystemLoader(Path(__file__).with_name("templates")),
    trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True, undefined=jinja2.StrictUndefined,
)
TEMPLATES.filters |= {"lines": _lines, "floats": _floats}
