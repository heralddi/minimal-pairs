from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

from minimal_pairs.data import align_pairs, build_pairs, read_items
from minimal_pairs.metrics import Comparison, Summary, compare, summarize


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="minimal-pairs",
        description="Score acceptability judgments on linguistic minimal pairs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    score = sub.add_parser("score", help="per-category summary of one model's predictions")
    score.add_argument("predictions", type=Path)
    score.add_argument("--output", type=Path, help="write CSV here instead of stdout")

    comp = sub.add_parser("compare", help="paired comparison of two models on the same pairs")
    comp.add_argument("predictions_a", type=Path)
    comp.add_argument("predictions_b", type=Path)
    comp.add_argument("--output", type=Path, help="write CSV here instead of stdout")
    comp.add_argument("--permutations", type=int, default=10000)
    comp.add_argument("--seed", type=int, default=7)

    args = parser.parse_args(argv)
    try:
        if args.command == "score":
            pairs = build_pairs(read_items(args.predictions))
            rows = summarize(pairs)
        else:
            pairs_a = build_pairs(read_items(args.predictions_a))
            pairs_b = build_pairs(read_items(args.predictions_b))
            aligned = align_pairs(pairs_a, pairs_b)
            rows = compare(aligned, permutations=args.permutations, seed=args.seed)
    except (OSError, ValueError) as err:
        raise SystemExit(f"error: {err}") from err

    write_rows(rows, args.output)


def write_rows(rows: list[Summary] | list[Comparison], output: Path | None) -> None:
    records = [asdict(row) for row in rows]
    for record in records:
        for key, value in record.items():
            if value is None:
                record[key] = ""
            elif key.endswith("_p") and value < 0.00005:
                # an exact p can be as small as 2/2^20, which four decimals
                # would print as 0.0000
                record[key] = f"{value:.1e}"
            elif isinstance(value, float):
                # p-values get an extra digit so the Monte Carlo floor of
                # 1/(permutations+1) does not print as 0.000
                digits = 4 if key.endswith("_p") else 3
                rounded = round(value, digits) + 0.0  # normalize -0.0
                record[key] = f"{rounded:.{digits}f}"
        _recompute_derived(record)

    if output is None:
        _dump(records, sys.stdout)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as f:
            _dump(records, f)


def _recompute_derived(record: dict[str, object]) -> None:
    """Recompute displayed difference columns from the displayed operands, so
    rounding each column independently cannot make a table contradict itself."""
    derived = [("consistency_gap", "item_accuracy", "pair_consistency")]
    derived += [
        (f"{m}_delta", f"{m}_a", f"{m}_b")
        for m in ("item_accuracy", "pair_consistency", "forced_choice")
    ]
    for target, left, right in derived:
        if record.get(target, "") == "" or record.get(left, "") == "" or not record.get(right):
            continue
        value = float(str(record[left])) - float(str(record[right])) + 0.0
        record[target] = f"{value:.3f}"


def _dump(records: list[dict[str, object]], stream: TextIO) -> None:
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()
