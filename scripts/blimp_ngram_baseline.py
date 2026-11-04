"""Score BLiMP paradigms with Kneser-Ney n-gram baselines.

Reproduces the numbers in RESULTS.md. Expects BLiMP paradigm files and the
WikiText-2 training text on disk; see RESULTS.md for the download commands.
Trains a bigram and a trigram model on the same sentences and writes four
files to the output directory: the prediction files blimp_bigram.csv and
blimp_trigram.csv, whose binary judgments come from the global oracle
threshold; blimp_critical_word.csv, which compares whole-sentence and
critical-word forced choice on the paradigms that have a critical word; and
blimp_thresholds.csv, which reports pair consistency under the global and
the per-paradigm oracle thresholds.

Usage:
    python scripts/blimp_ngram_baseline.py \
        --corpus wikitext2_train.txt \
        --output-dir results \
        data/*.jsonl
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from minimal_pairs.blimp import Stimulus, fit_oracle_threshold, read_blimp_jsonl, write_predictions
from minimal_pairs.data import Item, build_pairs
from minimal_pairs.metrics import OVERALL, Summary, paired_permutation_p, summarize
from minimal_pairs.ngram import KneserNeyLM, count_phrases, tokenize, wikitext_sentences

MODELS = {2: "bigram", 3: "trigram"}
CRITICAL_WORD_COLUMNS = [
    "paradigm",
    "order",
    "n_pairs",
    "whole_sentence_accuracy",
    "critical_word_accuracy",
    "critical_word_ties",
    "difference_p",
    "frequency_accuracy",
    "frequency_agreement",
]
THRESHOLD_COLUMNS = [
    "paradigm",
    "order",
    "n_pairs",
    "global_threshold",
    "global_pair_consistency",
    "paradigm_threshold",
    "paradigm_pair_consistency",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paradigms", type=Path, nargs="+", help="BLiMP .jsonl files")
    parser.add_argument("--corpus", type=Path, required=True, help="WikiText-2 training text")
    parser.add_argument("--discount", type=float, default=0.75)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    with args.corpus.open(encoding="utf-8") as f:
        sentences = [tokenize(sentence) for sentence in wikitext_sentences(f)]
    n_tokens = sum(len(sentence) for sentence in sentences)
    print(f"training text: {len(sentences)} sentences, {n_tokens} tokens", file=sys.stderr)

    stimuli = []
    for path in args.paradigms:
        stimuli.extend(read_blimp_jsonl(path))
    word_counts = count_phrases(
        sentences, {tuple(tokenize(s.critical_word)) for s in stimuli if s.critical_word}
    )

    critical_rows, threshold_rows = [], []
    for order, name in MODELS.items():
        model = KneserNeyLM(order=order, discount=args.discount)
        model.fit(sentences)
        print(f"trained order-{order} model, vocabulary {len(model.vocab)}", file=sys.stderr)

        scores: dict[str, float] = {}
        normalized: dict[str, float] = {}
        for s in stimuli:
            if s.sentence in scores:
                continue
            logprob, n_predicted = model.logprob(tokenize(s.sentence))
            scores[s.sentence] = logprob
            normalized[s.sentence] = logprob / n_predicted

        threshold = fit_oracle_threshold(
            [normalized[s.sentence] for s in stimuli], [s.label for s in stimuli]
        )
        print(f"oracle per-token threshold: {threshold:.4f}", file=sys.stderr)

        output = args.output_dir / f"blimp_{name}.csv"
        write_predictions(stimuli, scores, normalized, threshold, output)
        print(f"wrote {len(stimuli)} rows to {output}", file=sys.stderr)

        critical_rows += critical_word_rows(model, order, stimuli, scores, word_counts)
        threshold_rows += oracle_threshold_rows(order, stimuli, normalized, threshold)

    write_csv(
        args.output_dir / "blimp_critical_word.csv", CRITICAL_WORD_COLUMNS, sorted(critical_rows)
    )
    threshold_rows.sort(key=lambda row: (row[0] == OVERALL, row[0], row[1]))
    write_csv(args.output_dir / "blimp_thresholds.csv", THRESHOLD_COLUMNS, threshold_rows)


def by_paradigm(stimuli: list[Stimulus]) -> dict[str, list[tuple[Stimulus, Stimulus]]]:
    """(acceptable, unacceptable) stimuli per paradigm, in file order."""
    members: dict[str, dict[int, Stimulus]] = defaultdict(dict)
    for s in stimuli:
        members[s.pair_id][s.label] = s
    grouped: dict[str, list[tuple[Stimulus, Stimulus]]] = defaultdict(list)
    for pair in members.values():
        grouped[pair[1].category].append((pair[1], pair[0]))
    return grouped


def critical_word_rows(
    model: KneserNeyLM,
    order: int,
    stimuli: list[Stimulus],
    scores: dict[str, float],
    word_counts: Counter[tuple[str, ...]],
) -> list[list[object]]:
    """Whole-sentence against critical-word forced choice, per paradigm with
    a critical word.

    Comparisons are strict, so ties count as errors. The critical-word
    comparison scores only the word after the shared prefix, leaving out the
    tokens after it and the end of the sentence; critical_word_ties counts the
    pairs whose two critical words get the same log-probability, as when both
    are out of vocabulary. difference_p is the paired sign-flip p for the
    difference between the two accuracies.

    frequency_accuracy is the accuracy of choosing whichever critical word
    occurs more often in the training sentences, which does not depend on the
    model; frequency_agreement is the share of pairs, among those where the two
    counts differ, in which the critical-word comparison makes that choice (a
    tie makes neither choice).
    """
    rows: list[list[object]] = []
    for paradigm, pairs in by_paradigm(stimuli).items():
        if pairs[0][0].prefix is None:
            continue
        whole, critical, ties, frequency, agreement = [], [], [], [], []
        for good, bad in pairs:
            prefix = tokenize(good.prefix)
            good_word, bad_word = tokenize(good.critical_word), tokenize(bad.critical_word)
            good_logprob = model.word_logprob(prefix, good_word)
            bad_logprob = model.word_logprob(prefix, bad_word)
            whole.append(scores[good.sentence] > scores[bad.sentence])
            critical.append(good_logprob > bad_logprob)
            ties.append(good_logprob == bad_logprob)
            good_count, bad_count = word_counts[tuple(good_word)], word_counts[tuple(bad_word)]
            frequency.append(good_count > bad_count)
            if good_count > bad_count:
                agreement.append(good_logprob > bad_logprob)
            elif bad_count > good_count:
                agreement.append(bad_logprob > good_logprob)
        diffs = [float(w) - float(c) for w, c in zip(whole, critical, strict=True)]
        p = paired_permutation_p(diffs, permutations=10000, rng=random.Random(7))
        rows.append(
            [
                paradigm,
                order,
                len(pairs),
                f"{sum(whole) / len(pairs):.3f}",
                f"{sum(critical) / len(pairs):.3f}",
                sum(ties),
                f"{p:.4f}",
                f"{sum(frequency) / len(pairs):.3f}",
                f"{sum(agreement) / len(agreement):.3f}" if agreement else "",
            ]
        )
    return rows


def oracle_threshold_rows(
    order: int, stimuli: list[Stimulus], normalized: dict[str, float], global_threshold: float
) -> list[list[object]]:
    """Pair consistency under the global oracle threshold and under a
    separate oracle threshold fit to each paradigm, per paradigm and overall."""
    paradigm_thresholds = {}
    for paradigm, pairs in by_paradigm(stimuli).items():
        members = [s for pair in pairs for s in pair]
        paradigm_thresholds[paradigm] = fit_oracle_threshold(
            [normalized[s.sentence] for s in members], [s.label for s in members]
        )

    def summary(threshold_of) -> dict[str, Summary]:
        items = []
        for s in stimuli:
            prediction = int(normalized[s.sentence] > threshold_of(s))
            items.append(Item(s.pair_id, s.category, s.sentence, s.label, prediction))
        return {row.category: row for row in summarize(build_pairs(items))}

    global_rows = summary(lambda s: global_threshold)
    paradigm_rows = summary(lambda s: paradigm_thresholds[s.category])
    rows: list[list[object]] = []
    for category, row in global_rows.items():
        threshold = paradigm_thresholds.get(category)
        rows.append(
            [
                category,
                order,
                row.n_pairs,
                f"{global_threshold:.4f}",
                f"{row.pair_consistency:.3f}",
                "" if threshold is None else f"{threshold:.4f}",
                f"{paradigm_rows[category].pair_consistency:.3f}",
            ]
        )
    return rows


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
