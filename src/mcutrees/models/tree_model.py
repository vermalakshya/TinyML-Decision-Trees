"""The trained model that every trainer returns. model.json holds all of it.

A tree asks "is this number above the threshold?" until it reaches a leaf, and the leaf adds to the scores. Everything that
is added up is a whole number, so Python and the C code get exactly the same scores:

    classification   the class with the highest score wins; with a single score, a score above 0 means class 1
    regression       the answer is score / 2**shift
    forecasting      one score per step; the answer is score / 2**shift + the newest sample
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT = 1                      # version of model.json
SEED = 0                        # every trainer is repeatable
LARGEST_LEAF = 2**15 - 1
LARGEST_SCORE = 2**31 - 1


@dataclass(frozen=True)
class Tree:
    """One entry per node. Node 0 is the first question."""

    feature: np.ndarray         # the feature the question is about, -1 for a leaf
    threshold: np.ndarray       # float32: above it goes right, all else left
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray           # [nodes, scores it adds to]: what a leaf adds
    output: int | None = None   # the only score this tree adds to, None for all scores

    @property
    def questions(self) -> int:
        return int((self.feature >= 0).sum())

    def leaves(self, features: np.ndarray) -> np.ndarray:
        """The leaf that each row ends in."""
        node = np.zeros(len(features), dtype=np.int64)
        rows = np.arange(len(features))
        while len(rows := rows[self.feature[node[rows]] >= 0]):
            at = node[rows]
            above = features[rows, self.feature[at]] > self.threshold[at]
            node[rows] = np.where(above, self.right[at], self.left[at])
        return node


@dataclass(frozen=True)
class TreeModel:
    type: str                   # decision_tree, boosting, ...
    task: str
    shape: tuple[int, int, int]     # of a feature row, as in Table
    trees: tuple[Tree, ...]
    base: np.ndarray            # the scores before the first tree
    shift: int = 0
    newest: int | None = None   # forecasting: the feature with the newest sample
    positions: int = 1          # shared boosting: how often all trees run ...
    step: int = 0               # ... and how many features further on each time

    def __post_init__(self) -> None:
        most = np.abs(self.base.astype(np.int64))
        for tree in self.trees:
            most[_scores_of(tree)] += np.abs(tree.value).max(axis=0) * self.positions
        if most.max() > LARGEST_SCORE:
            raise ValueError("the scores do not fit in 32 bits")

    @property
    def questions(self) -> int:
        return sum(tree.questions for tree in self.trees)

    def scores(self, features: np.ndarray) -> np.ndarray:
        """The whole-number scores of every row, [rows, scores]."""
        total = np.zeros((len(features), len(self.base)), dtype=np.int64) + self.base
        for tree in self.trees:
            for position in range(self.positions):
                total[:, _scores_of(tree)] += tree.value[tree.leaves(features[:, position * self.step:])]
        return total

    def predict(self, features: np.ndarray) -> np.ndarray:
        """The class index or value of every row; [rows, horizon] for forecasting."""
        scores = self.scores(features)
        if self.task == "classification":
            return scores.argmax(axis=1) if scores.shape[1] > 1 else (scores[:, 0] > 0).astype(np.int64)
        answers = scores.astype(np.float32) * np.float32(2.0**-self.shift)
        if self.task == "regression":
            return answers[:, 0]
        return answers if self.newest is None else features[:, [self.newest]] + answers

    def save(self, path: Path, about: dict) -> None:
        """Write model.json. `about` says what the model is for: its name, classes and features."""
        content = {"format": FORMAT, **about}
        content |= {key: value for key, value in vars(self).items() if key != "trees" and value is not None}
        lines = [f"  {json.dumps(key)}: {json.dumps(value, default=_plain)}" for key, value in content.items()]
        trees = ",\n".join(f"    {json.dumps(tree, default=_plain)}" for tree in self.trees)
        path.write_text("{\n" + ",\n".join(lines) + f',\n  "trees": [\n{trees}\n  ]\n}}\n', encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TreeModel":
        content = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            type=content["type"],
            task=content["task"],
            shape=tuple(content["shape"]),
            trees=tuple(Tree(**_arrays(tree)) for tree in content["trees"]),
            base=np.array(content["base"], np.int32),
            shift=content["shift"],
            newest=content.get("newest"),
            positions=content["positions"],
            step=content["step"],
        )


def task_of(targets: np.ndarray) -> str:
    if targets.ndim == 2:
        return "forecasting"
    return "classification" if targets.dtype.kind in "iu" else "regression"


def make_tree(feature, threshold, left, right, value, output: int | None = None) -> Tree:
    """A tree from the arrays of a scikit-learn tree, where a leaf has no left child. `value` is already whole."""
    feature, left, right = (np.asarray(nodes, np.int64) for nodes in (feature, left, right))    # some are unsigned
    leaf = left < 0
    return Tree(
        feature=np.where(leaf, -1, feature).astype(np.int32),
        threshold=_float32_thresholds(np.where(leaf, 0.0, threshold)),
        left=np.where(leaf, -1, left).astype(np.int32),
        right=np.where(leaf, -1, right).astype(np.int32),
        value=np.where(leaf[:, None], value, 0).astype(np.int32),
        output=output,
    )


def whole_number_model(model_type: str, task: str, shape: tuple[int, int, int], trees: list[dict], base: np.ndarray,
                       positions: int = 1, step: int = 0) -> TreeModel:
    """Turn leaves with fractions into whole numbers, as fine as 16-bit leaves and the largest score allow.

    Each of `trees` holds the arguments of make_tree.
    """
    leaves = [np.abs(tree["value"][np.asarray(tree["left"], np.int64) < 0]).max(axis=0) for tree in trees]
    largest_score = np.abs(base).astype(np.float64)
    for tree, largest in zip(trees, leaves):
        largest_score[slice(None) if tree.get("output") is None else [tree["output"]]] += largest * positions
    room = min(LARGEST_LEAF / max(np.max(leaves), 1e-12), (LARGEST_SCORE - 1024) / max(largest_score.max(), 1e-12))
    shift = int(np.clip(np.floor(np.log2(room)), -60, 60))
    whole = tuple(make_tree(**tree | {"value": round_half_away(tree["value"] * 2.0**shift)}) for tree in trees)
    whole_base = round_half_away(base * 2.0**shift).astype(np.int32)
    return TreeModel(model_type, task, shape, whole, whole_base, shift, positions=positions, step=step)


def round_half_away(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def _float32_thresholds(thresholds: np.ndarray) -> np.ndarray:
    """The highest float32 that is not above each threshold, so that every float32 feature gets the same answer."""
    rounded = thresholds.astype(np.float32)
    above = rounded > thresholds
    rounded[above] = np.nextafter(rounded[above], np.float32(-np.inf))
    return rounded + np.float32(0)      # -0.0 becomes 0.0


def _scores_of(tree: Tree) -> slice | list[int]:
    return slice(None) if tree.output is None else [tree.output]


def _plain(value: object) -> object:
    """For JSON: arrays as lists, dataclasses as objects without empty fields."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return {key: field for key, field in vars(value).items() if field is not None}


def _arrays(fields: dict) -> dict:
    """The lists of a JSON object as arrays."""
    return {
        key: np.array(value, np.float32 if key == "threshold" else np.int32) if isinstance(value, list) else value
        for key, value in fields.items()
    }
