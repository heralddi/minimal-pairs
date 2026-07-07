"""Score BLiMP paradigms with a Kneser-Ney n-gram baseline.

Reproduces the numbers in RESULTS.md. Expects BLiMP paradigm files and a
plain-text training corpus on disk; see RESULTS.md for the download commands.

Usage:
    python scripts/blimp_ngram_baseline.py \
        --corpus wikitext2_train.txt \
        --order 3 \
        --output results/blimp_trigram.csv \
        data/*.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from minimal_pairs.blimp import fit_oracle_threshold, read_blimp_jsonl, write_predictions
from minimal_pairs.ngram import KneserNeyLM, tokenize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paradigms", type=Path, nargs="+", help="BLiMP .jsonl files")
    parser.add_argument("--corpus", type=Path, required=True, help="plain-text training corpus")
    parser.add_argument("--order", type=int, default=3, choices=(2, 3))
    parser.add_argument("--discount", type=float, default=0.75)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model = KneserNeyLM(order=args.order, discount=args.discount)
    with args.corpus.open(encoding="utf-8") as f:
        # WikiText escapes hyphens and number separators as @-@ / @,@ / @.@;
        # undo that so evaluation text tokenizes the same way.
        model.fit(
            tokenize(line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", "."))
            for line in f
        )
    print(f"trained order-{args.order} model, vocabulary {len(model.vocab)}", file=sys.stderr)

    stimuli = []
    for path in args.paradigms:
        stimuli.extend(read_blimp_jsonl(path))

    scores: dict[str, float] = {}
    normalized: dict[str, float] = {}
    for s in stimuli:
        if s.sentence in scores:
            continue
        logprob, n_tokens = model.logprob(tokenize(s.sentence))
        scores[s.sentence] = logprob
        normalized[s.sentence] = logprob / n_tokens

    threshold = fit_oracle_threshold(
        [normalized[s.sentence] for s in stimuli], [s.label for s in stimuli]
    )
    print(f"oracle per-token threshold: {threshold:.4f}", file=sys.stderr)

    write_predictions(stimuli, scores, normalized, threshold, args.output)
    print(f"wrote {len(stimuli)} rows to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
