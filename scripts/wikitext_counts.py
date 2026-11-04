"""Count phrases in the WikiText-2 training text as the n-gram baselines see it.

Applies the preprocessing of blimp_ngram_baseline.py (headings dropped,
paragraphs split into sentences, then tokenize) and writes, as CSV to stdout,
how often each phrase given on the command line occurs within a sentence,
after tokenizing the phrase the same way. RESULTS.md quotes these counts.

Usage:
    python scripts/wikitext_counts.py --corpus wikitext2_train.txt \
        "this sketch" "this sketches" "sketches ."
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from minimal_pairs.ngram import count_phrases, tokenize, wikitext_sentences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phrases", nargs="+")
    parser.add_argument("--corpus", type=Path, required=True, help="WikiText-2 training text")
    args = parser.parse_args()

    with args.corpus.open(encoding="utf-8") as f:
        sentences = [tokenize(sentence) for sentence in wikitext_sentences(f)]
    tokenized = [tuple(tokenize(phrase)) for phrase in args.phrases]
    counts = count_phrases(sentences, tokenized)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["phrase", "count"])
    for phrase, tokens in zip(args.phrases, tokenized, strict=True):
        writer.writerow([phrase, counts[tokens]])


if __name__ == "__main__":
    main()
