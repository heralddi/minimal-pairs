"""Converting BLiMP paradigms (Warstadt et al., 2020) to the prediction CSV.

BLiMP ships each paradigm as JSON lines with sentence_good / sentence_bad
fields. This module turns scored paradigms into rows of the CSV schema that
`minimal-pairs score` consumes, and keeps each record's metadata: UID,
field, linguistics_term, pairID and, where one_prefix_method is set, the
shared prefix and the two critical words.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Stimulus:
    """One sentence of a BLiMP pair; category is the paradigm's UID.

    For paradigms with one_prefix_method, the two sentences of a pair share
    prefix and differ in the word that follows it, critical_word; both are
    None for other paradigms.
    """

    pair_id: str
    category: str
    sentence: str
    label: int
    field: str | None = None
    linguistics_term: str | None = None
    blimp_pair_id: str | None = None
    prefix: str | None = None
    critical_word: str | None = None


def read_blimp_jsonl(path: Path) -> list[Stimulus]:
    stimuli = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            record = json.loads(line)
            paradigm = record.get("UID", path.stem)
            pair_id = f"{paradigm}_{i}"
            one_prefix = record.get("one_prefix_method", False)
            for label, member in ((1, "good"), (0, "bad")):
                stimuli.append(
                    Stimulus(
                        pair_id,
                        paradigm,
                        record[f"sentence_{member}"],
                        label,
                        field=record.get("field"),
                        linguistics_term=record.get("linguistics_term"),
                        blimp_pair_id=record.get("pairID"),
                        prefix=record["one_prefix_prefix"] if one_prefix else None,
                        critical_word=record[f"one_prefix_word_{member}"] if one_prefix else None,
                    )
                )
    if not stimuli:
        raise ValueError(f"{path.name}: no records")
    return stimuli


def fit_oracle_threshold(scores: list[float], labels: list[int]) -> float:
    """Threshold on a score that maximizes accuracy of predicting label 1
    for score > threshold — fit on the evaluation data itself, so it is an
    upper bound on what any global threshold can achieve."""
    if len(scores) != len(labels) or not scores:
        raise ValueError("scores and labels must be non-empty and parallel")
    ranked = sorted(zip(scores, labels, strict=True))
    # Accuracy of threshold below everything: all predicted acceptable.
    best_correct = correct = sum(labels)
    best_threshold = ranked[0][0] - 1.0
    for i, (score, label) in enumerate(ranked):
        # Moving the threshold above this score flips its prediction to 0.
        correct += 1 if label == 0 else -1
        if i + 1 < len(ranked) and ranked[i + 1][0] == score:
            continue
        if correct > best_correct:
            best_correct = correct
            if i + 1 < len(ranked):
                best_threshold = (score + ranked[i + 1][0]) / 2
            else:
                best_threshold = score + 1.0
    return best_threshold


def write_predictions(
    stimuli: list[Stimulus],
    scores: dict[str, float],
    normalized: dict[str, float],
    threshold: float,
    output: Path,
) -> None:
    """Write the prediction CSV: raw scores for forced choice, thresholded
    per-token scores for the binary judgment."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["pair_id", "category", "sentence", "label", "prediction", "score"])
        for s in stimuli:
            prediction = 1 if normalized[s.sentence] > threshold else 0
            score = f"{scores[s.sentence]:.4f}"
            writer.writerow([s.pair_id, s.category, s.sentence, s.label, prediction, score])
