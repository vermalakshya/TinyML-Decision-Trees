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
LIMIT = 16383                   # shared trees see whole numbers up to this, so a difference of two fits in 16 bits
CHUNK = 4096                    # rows of a shared model scored at once, to save memory
LARGEST_LEAF = 2**15 - 1
LARGEST_SCORE = 2**31 - 1
LARGEST_CLASS_SCORE = 2**24     # the C code returns class scores as float32, which holds whole numbers up to this


@dataclass(frozen=True)
class Tree:
    """One entry per node. Node 0 is the first question."""

    feature: np.ndarray         # the number the question is about, -1 for a leaf
    threshold: np.ndarray       # float32: above it goes right, all else left
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray           # [nodes, scores it adds to]: what a leaf adds
    output: int | None = None   # the only score this tree adds to, None for all scores

    @property
    def questions(self) -> int:
        return int((self.feature >= 0).sum())

    def leaves(self, numbers: np.ndarray) -> np.ndarray:
        """The leaf that each row ends in."""
        node = np.zeros(len(numbers), dtype=np.int64)
        rows = np.arange(len(numbers))
        while len(rows := rows[self.feature[node[rows]] >= 0]):
            at = node[rows]
            above = numbers[rows, self.feature[at]] > self.threshold[at]
            node[rows] = np.where(above, self.right[at], self.left[at])
        return node


@dataclass(frozen=True)
class FrameView:
    """What shared trees see. The same trees run at several positions of the feature row, and all their scores are added up.

    At each position they see `frames` frames, as 16-bit whole numbers: feature * scale - centre. A question is about one
    number, or about the difference of two.
    """

    shape: tuple[int, int, int]     # signals, frames, values per frame of a feature row
    frames: int                 # from the first to the last frame a tree sees
    step: int                   # frames from one position to the next
    spacing: int                # 1 uses every frame, 2 every second one, ...
    scale: np.ndarray           # float32 powers of two: one per signal, or one per signal and value
    centre: np.ndarray          # int32, like scale
    questions: np.ndarray       # [n, 2]: a number, and the one to subtract or -1

    @property
    def positions(self) -> int:
        return (self.shape[1] - self.frames) // self.step + 1

    def numbers(self, features: np.ndarray) -> np.ndarray:
        """[rows, features] -> [rows * positions, questions]"""
        signals, frames, values = self.shape
        scale, centre = self.scale.reshape(signals, 1, -1), self.centre.reshape(signals, 1, -1)
        scaled = features.reshape(-1, signals, frames, values).astype(np.float64) * scale
        whole = np.trunc(np.clip(scaled, centre - LIMIT, centre + LIMIT)).astype(np.int32) - centre

        first = np.arange(self.positions) * self.step
        seen = first[:, None] + np.arange(0, self.frames, self.spacing)     # [positions, frames seen]
        windows = whole[:, :, seen].transpose(0, 2, 1, 3, 4).reshape(len(features) * self.positions, -1)
        number, other = self.questions.T
        return (windows[:, number] - np.where(other >= 0, windows[:, other], 0)).astype(np.int16)


@dataclass(frozen=True)
class TreeModel:
    type: str                   # decision_tree, boosting, ...
    task: str
    shape: tuple[int, int, int]     # of a feature row, as in Table
    trees: tuple[Tree, ...]
    base: np.ndarray            # the scores before the first tree
    shift: int = 0
    newest: int | None = None   # forecasting: the feature with the newest sample
    view: FrameView | None = None   # shared trees only

    def __post_init__(self) -> None:
        most = np.abs(self.base.astype(np.int64))
        for tree in self.trees:
            most[_scores_of(tree)] += np.abs(tree.value).max(axis=0) * (self.view.positions if self.view else 1)
        if most.max() > LARGEST_SCORE:
            raise ValueError("the scores do not fit in 32 bits")

    @property
    def questions(self) -> int:
        return sum(tree.questions for tree in self.trees)

    def scores(self, features: np.ndarray) -> np.ndarray:
        """The whole-number scores of every row, [rows, scores]."""
        if self.view is None:
            return self.base + self._add_up(features)
        parts = []
        for start in range(0, len(features), CHUNK):
            sums = self._add_up(self.view.numbers(features[start:start + CHUNK]))
            parts.append(sums.reshape(-1, self.view.positions, len(self.base)).sum(axis=1))
        return self.base + np.concatenate(parts)

    def _add_up(self, numbers: np.ndarray) -> np.ndarray:
        total = np.zeros((len(numbers), len(self.base)), dtype=np.int64)
        for tree in self.trees:
            total[:, _scores_of(tree)] += tree.value[tree.leaves(numbers)]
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
        view = content.get("view")
        return cls(
            type=content["type"],
            task=content["task"],
            shape=tuple(content["shape"]),
            trees=tuple(Tree(**_arrays(tree, "threshold")) for tree in content["trees"]),
            base=np.array(content["base"], np.int32),
            shift=content["shift"],
            newest=content.get("newest"),
            view=FrameView(**_arrays(view, "scale") | {"shape": tuple(view["shape"])}) if view else None,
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


def whole_number_model(model_type: str, task: str, shape: tuple[int, int, int], trees: list[dict], base: np.ndarray) -> TreeModel:
    """Turn leaves with fractions into whole numbers, as fine as 16-bit leaves and the largest score allow.

    Each of `trees` holds the arguments of make_tree.
    """
    leaves = [np.abs(tree["value"][np.asarray(tree["left"], np.int64) < 0]).max(axis=0) for tree in trees]
    largest_score = np.abs(base).astype(np.float64)
    for tree, largest in zip(trees, leaves):
        largest_score[slice(None) if tree.get("output") is None else [tree["output"]]] += largest
    limit = LARGEST_CLASS_SCORE if task == "classification" else LARGEST_SCORE
    room = min(LARGEST_LEAF / max(np.max(leaves), 1e-12), (limit - 1024) / max(largest_score.max(), 1e-12))
    shift = int(np.clip(np.floor(np.log2(room)), -60, 60))
    whole = tuple(make_tree(**tree | {"value": round_half_away(tree["value"] * 2.0**shift)}) for tree in trees)
    return TreeModel(model_type, task, shape, whole, round_half_away(base * 2.0**shift).astype(np.int32), shift)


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


def _arrays(fields: dict, float_field: str) -> dict:
    """The lists of a JSON object as arrays."""
    return {
        key: np.array(value, np.float32 if key == float_field else np.int32) if isinstance(value, list) else value
        for key, value in fields.items()
    }
