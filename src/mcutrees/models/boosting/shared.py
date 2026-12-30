"""Shared gradient boosting: the same trees run at every time step, and all their scores are added up.

A tree sees `frames_per_tree` frames at a time. A leaf that is reached at three positions counts three times, so the leaf
scores are fitted to that sum. As in compressed.py, a round grows one tree with a score for every class in each leaf.

The firmware can keep the scores of earlier frames and only calculate the newest one. Presets that subtract the mean of the
window would make those kept scores wrong. `differences_only` is for them: every question is then about the difference of two
samples of one signal, in which the mean drops out.
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from ... import UserError
from ...features.timeseries import Table
from ..tree_model import CHUNK, LIMIT, SEED, FrameView, TreeModel, round_half_away
from .compressed import BINS, EIGHT_BIT, FOUR_BIT, L2, probabilities, round_scores, tree_from_bins

BATCH = 100_000                 # row positions handled at once, to save memory
VIEWS = 20_000                  # row positions that choose the questions of one tree, drawn anew for every tree
DIFFERENCES = 64                # differences that the questions can use, twice as many if they are all there is
MOST_NUMBERS = 254              # numbers a tree can see, so that the C code can count them in one byte ...
MOST_NUMBERS_WIDE = 1024        # ... or in two, if a single frame has more


def train(table: Table, settings: dict) -> TreeModel:
    features, targets = table.features, table.targets
    rng = np.random.default_rng(SEED)

    signals, _, values = table.shape
    frames = settings["frames_per_tree"]
    spacing = _spacing(table.shape, frames)
    questions = _draw_questions(signals, len(range(0, frames, spacing)) * values, settings["differences_only"], rng)
    some = features[np.sort(rng.choice(len(features), min(len(features), 4000), replace=False))]
    scale, centre = _fit_scale(some, table.shape)
    hop = -(-frames // 3)       # positions overlap by two thirds
    view = FrameView(table.shape, frames, hop, spacing, scale, centre, questions.astype(np.int32))
    edges = _thresholds(view.numbers(some), rng)
    bins = _bin(view, features, edges)

    classes = int(targets.max()) + 1
    if classes == 2:            # one score, above 0 means class 1
        is_class, largest = (targets == 1).astype(np.float32)[:, None], EIGHT_BIT
        base = np.log(is_class.mean(axis=0) / (1 - is_class.mean(axis=0)))
    else:
        is_class, largest = np.eye(classes, dtype=np.float32)[targets], FOUR_BIT
        base = np.log(is_class.mean(axis=0))
    scores = np.tile(base, (len(targets), 1))

    trees = []                  # (scikit-learn tree, whole leaf scores, step)
    for _ in range(settings["rounds"]):
        chance = probabilities(scores)
        gradient = (chance - is_class).astype(np.float32)
        curvature = np.maximum(chance * (1 - chance), 1e-6).astype(np.float32)
        tree = _grow(bins, gradient, view.positions, settings, rng)
        if trees and tree.node_count == 1:      # nothing left to learn
            break
        visits = _count_visits(tree, bins, len(targets))
        change = settings["learning_rate"] * _fit_leaves(visits, gradient, curvature)
        if classes > 2:
            change -= change.mean(axis=1, keepdims=True)    # the same amount for every class changes nothing
        whole, step = round_scores(change, visits.sum(axis=0), largest)
        scores += visits @ (whole * 2.0**step)
        trees.append((tree, whole, step))

    shift = max(0, -min(step for *_, step in trees))
    return TreeModel(
        type="shared_boosting",
        task="classification",
        shape=table.shape,
        trees=tuple(tree_from_bins(tree, whole * 2.0**(step + shift), edges) for tree, whole, step in trees),
        base=round_half_away(base * 2.0**shift).astype(np.int32),
        shift=shift,
        view=view,
    )


def _spacing(shape: tuple[int, int, int], frames: int) -> int:
    """Leave out frames until a tree does not see too many numbers: 1 keeps every frame, 2 every second one."""
    per_frame = shape[0] * shape[2]
    if per_frame > MOST_NUMBERS_WIDE:
        raise UserError(f"shared_boosting allows {MOST_NUMBERS_WIDE} values per frame, not {per_frame}")
    most = MOST_NUMBERS if per_frame <= MOST_NUMBERS else MOST_NUMBERS_WIDE
    spacing = 1
    while len(range(0, frames, spacing)) * per_frame > most:
        spacing += 1
    return spacing


def _draw_questions(signals: int, per_signal: int, differences_only: bool, rng: np.random.Generator) -> np.ndarray:
    """What a question can be about: a number (n, -1) or a difference (n, m). The numbers are in the order of a feature row."""
    count = signals * per_signal
    if differences_only:
        number = rng.integers(0, count, 2 * DIFFERENCES)
        first = number // per_signal * per_signal       # of the same signal
        other = first + (number - first + rng.integers(1, per_signal, len(number))) % per_signal
        return np.stack([number, other], axis=1)
    number = rng.integers(0, count, DIFFERENCES if count > 1 else 0)
    other = (number + rng.integers(1, max(count, 2), len(number))) % count
    single = np.stack([np.arange(count), np.full(count, -1)], axis=1)
    return np.concatenate([single, np.stack([number, other], axis=1)])


def _fit_scale(features: np.ndarray, shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Spread the features over the 16-bit range, with room for twice the usual values.

    One scale per signal, or one per signal and value if the values of a frame have very different sizes.
    """
    cells = features.astype(np.float64).reshape(-1, *shape)

    def fit(axes: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        low, high = np.quantile(cells, [0.001, 0.999], axis=axes)
        middle, half = (low + high) / 2, np.maximum((high - low) / 2, 1e-9)
        exponent = np.floor(np.log2(LIMIT / (2 * half)))
        exact = np.floor(np.log2(2.0**23 / np.maximum(np.abs(middle), 1e-9)))      # float32 has 24 bits
        return np.clip(np.minimum(exponent, exact), -40, 40), middle

    exponent, middle = fit((0, 2, 3))
    if shape[2] > 1:
        fine_exponent, fine_middle = fit((0, 2))
        if (fine_exponent - exponent[:, None]).max() > 5:
            exponent, middle = fine_exponent, fine_middle
    return (2.0**exponent).astype(np.float32), np.trunc(middle * 2.0**exponent).astype(np.int32)


def _thresholds(numbers: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """The thresholds that are tried for every question."""
    some = numbers[np.sort(rng.choice(len(numbers), min(len(numbers), VIEWS), replace=False))]
    points = np.linspace(0, 1, BINS + 1)[1:-1]
    return [np.unique(np.floor(np.quantile(column, points)).astype(np.int64)) for column in some.T]


def _bin(view: FrameView, features: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    """[rows * positions, questions]: between which thresholds each number lies."""
    bins = np.empty((len(features) * view.positions, len(edges)), dtype=np.uint8)
    for start in range(0, len(features), CHUNK):
        numbers = view.numbers(features[start:start + CHUNK])
        part = bins[start * view.positions:][:len(numbers)]
        for question, edge in enumerate(edges):
            part[:, question] = np.searchsorted(edge, numbers[:, question], side="left")
    return bins


def _grow(bins: np.ndarray, gradient: np.ndarray, positions: int, settings: dict, rng: np.random.Generator):
    views = rng.choice(len(bins), min(len(bins), VIEWS), replace=False)
    return DecisionTreeRegressor(
        max_depth=settings["depth"],
        min_samples_leaf=settings["min_rows_per_leaf"],
        max_features=0.5,
        random_state=int(rng.integers(2**31)),
    ).fit(bins[views], -gradient[views // positions]).tree_


def _count_visits(tree, bins: np.ndarray, rows: int) -> np.ndarray:
    """[rows, leaves]: how often each row reaches each leaf."""
    parts = (bins[start:start + BATCH].astype(np.float32) for start in range(0, len(bins), BATCH))
    node = np.concatenate([tree.apply(part) for part in parts])
    leaf, leaves = np.searchsorted(np.flatnonzero(tree.children_left < 0), node), tree.n_leaves
    cell = np.repeat(np.arange(rows), len(bins) // rows) * leaves + leaf
    return np.bincount(cell, minlength=rows * leaves).reshape(rows, leaves).astype(np.float32)


def _fit_leaves(visits: np.ndarray, gradient: np.ndarray, curvature: np.ndarray) -> np.ndarray:
    """[leaves, scores]: the best change of all leaves together, because one row can reach several of them."""
    changes = []
    for slope, bend in zip(gradient.T, curvature.T):
        total_bend = (visits.T @ (visits * bend[:, None])).astype(np.float64) + L2 * np.eye(visits.shape[1])
        total_slope = (visits.T @ slope).astype(np.float64)
        changes.append(np.linalg.solve(total_bend, -total_slope))
    return np.stack(changes, axis=1)
