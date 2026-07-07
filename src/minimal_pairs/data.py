"""Reading and validating minimal-pair prediction files.

Input is a CSV with one row per sentence and columns pair_id, category,
sentence, label, prediction, plus an optional score column (a sentence
log-probability or similar). Each pair_id must cover exactly two rows: one
acceptable sentence (label 1) and one unacceptable sentence (label 0) from
the same category.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REQUIRED_COLUMNS = ("pair_id", "category", "sentence", "label", "prediction")


@dataclass(frozen=True)
class Item:
    pair_id: str
    category: str
    sentence: str
    label: int
    prediction: int
    score: float | None = None

    @property
    def correct(self) -> bool:
        return self.label == self.prediction


@dataclass(frozen=True)
class Pair:
    """A minimal pair, ordered acceptable sentence first."""

    pair_id: str
    category: str
    items: tuple[Item, Item]

    @property
    def item_accuracy(self) -> float:
        return sum(item.correct for item in self.items) / 2

    @property
    def consistent(self) -> bool:
        return all(item.correct for item in self.items)

    @property
    def both_accepted(self) -> bool:
        return self.items[0].prediction == 1 and self.items[1].prediction == 1

    @property
    def both_rejected(self) -> bool:
        return self.items[0].prediction == 0 and self.items[1].prediction == 0

    @property
    def forced_choice_correct(self) -> bool | None:
        """Whether the acceptable sentence outscores the unacceptable one.

        None when scores are absent. A tie counts as incorrect, following the
        strict inequality used by BLiMP.
        """
        acceptable, unacceptable = self.items
        if acceptable.score is None or unacceptable.score is None:
            return None
        return acceptable.score > unacceptable.score


def read_items(path: Path) -> list[Item]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(missing)}")
        has_score = "score" in fieldnames
        items = []
        for row in reader:
            line = reader.line_num
            items.append(
                Item(
                    pair_id=row["pair_id"],
                    category=row["category"],
                    sentence=row["sentence"],
                    label=_binary(row["label"], "label", path, line),
                    prediction=_binary(row["prediction"], "prediction", path, line),
                    score=_score(row["score"], path, line) if has_score else None,
                )
            )
    if not items:
        raise ValueError(f"{path.name}: no data rows")
    return items


def _binary(value: str | None, column: str, path: Path, line: int) -> int:
    if value not in ("0", "1"):
        raise ValueError(f"{path.name} line {line}: {column} must be 0 or 1, got {value!r}")
    return int(value)


def _score(value: str | None, path: Path, line: int) -> float | None:
    if value is None or value.strip() == "":
        return None
    try:
        score = float(value)
    except ValueError:
        msg = f"{path.name} line {line}: score must be a number, got {value!r}"
        raise ValueError(msg) from None
    if not math.isfinite(score):
        raise ValueError(f"{path.name} line {line}: score must be finite, got {value!r}")
    return score


def build_pairs(items: list[Item]) -> list[Pair]:
    grouped: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        grouped[item.pair_id].append(item)

    pairs = []
    for pair_id, members in grouped.items():
        if len(members) != 2:
            raise ValueError(f"pair {pair_id}: expected 2 rows, got {len(members)}")
        if {members[0].label, members[1].label} != {0, 1}:
            raise ValueError(f"pair {pair_id}: needs one label-1 and one label-0 sentence")
        if members[0].category != members[1].category:
            raise ValueError(f"pair {pair_id}: sentences are in different categories")
        if members[0].sentence == members[1].sentence:
            raise ValueError(f"pair {pair_id}: the two sentences are identical")
        acceptable, unacceptable = sorted(members, key=lambda m: m.label, reverse=True)
        pairs.append(Pair(pair_id, acceptable.category, (acceptable, unacceptable)))
    return pairs


def align_pairs(pairs_a: list[Pair], pairs_b: list[Pair]) -> list[tuple[Pair, Pair]]:
    """Match two models' pairs by pair_id, requiring identical stimuli.

    A paired comparison is only meaningful when both models judged the same
    sentences, so any mismatch in pair ids, sentences, or labels is an error.
    """
    b_by_id = {pair.pair_id: pair for pair in pairs_b}
    only_a = [p.pair_id for p in pairs_a if p.pair_id not in b_by_id]
    only_b = sorted(set(b_by_id) - {p.pair_id for p in pairs_a})
    if only_a or only_b:
        raise ValueError(
            f"prediction files cover different pairs (only in first: {only_a or 'none'}, "
            f"only in second: {only_b or 'none'})"
        )

    aligned = []
    for a in pairs_a:
        b = b_by_id[a.pair_id]
        for item_a, item_b in zip(a.items, b.items, strict=True):
            if (item_a.sentence, item_a.label) != (item_b.sentence, item_b.label):
                raise ValueError(f"pair {a.pair_id}: files disagree on sentences or labels")
        aligned.append((a, b))
    return aligned
