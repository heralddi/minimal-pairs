"""Metrics over minimal pairs.

Two evaluation protocols from the targeted-evaluation literature:

- Forced choice (BLiMP-style): a pair is correct when the model assigns the
  acceptable sentence a higher score than the unacceptable one. Requires a
  score column; threshold-free.
- Classification (CoLA-style): the model labels each sentence independently.
  Item accuracy is the fraction of sentences labeled correctly; pair
  consistency is the fraction of pairs with both sentences correct.

Metric definitions and the relationship between the protocols are laid out
in the README. The two sentences in a pair share a frame, so the pair, not
the sentence, is the independent unit in all resampling below.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, quantiles

from minimal_pairs.data import Pair

OVERALL = "overall"

# Below this many pairs a percentile-bootstrap interval is dominated by the
# handful of attainable resamples, so no interval is reported.
MIN_PAIRS_FOR_CI = 10


@dataclass(frozen=True)
class Summary:
    category: str
    n_pairs: int
    item_accuracy: float
    pair_consistency: float
    consistency_gap: float
    gap_ci_low: float | None
    gap_ci_high: float | None
    forced_choice_accuracy: float | None
    both_accepted: float
    both_rejected: float


@dataclass(frozen=True)
class Comparison:
    category: str
    n_pairs: int
    item_accuracy_a: float
    item_accuracy_b: float
    item_accuracy_delta: float
    item_accuracy_p: float
    pair_consistency_a: float
    pair_consistency_b: float
    pair_consistency_delta: float
    pair_consistency_p: float
    forced_choice_a: float | None
    forced_choice_b: float | None
    forced_choice_delta: float | None
    forced_choice_p: float | None


def _gap(pairs: Sequence[Pair]) -> float:
    return _rate(p.item_accuracy for p in pairs) - _rate(p.consistent for p in pairs)


def _rate(values) -> float:
    # statistics.mean returns int/Fraction for all-int input; keep columns float
    return float(mean(values))


def _by_category(pairs: Sequence[Pair]) -> dict[str, list[Pair]]:
    grouped: dict[str, list[Pair]] = defaultdict(list)
    for pair in pairs:
        grouped[pair.category].append(pair)
    return grouped


def _forced_choice_rate(pairs: Sequence[Pair]) -> float | None:
    outcomes = [p.forced_choice_correct for p in pairs]
    if any(o is None for o in outcomes):
        return None
    return _rate(outcomes)


def bootstrap_gap_ci(
    pairs: Sequence[Pair], samples: int, rng: random.Random
) -> tuple[float, float]:
    """95% percentile-bootstrap interval for the consistency gap.

    Resamples whole pairs with replacement. The gap lives on [0, 1], so the
    interval is asymmetric near 0 and its coverage approximate; it flags
    when a gap could plausibly be resampling noise.
    """
    if samples < 100:
        raise ValueError("bootstrap needs at least 100 samples for a stable interval")
    gaps = sorted(_gap([rng.choice(pairs) for _ in pairs]) for _ in range(samples))
    cuts = quantiles(gaps, n=40, method="inclusive")  # cut points every 2.5%
    return cuts[0], cuts[-1]


def paired_permutation_p(diffs: Sequence[float], permutations: int, rng: random.Random) -> float:
    """Two-sided sign-flip permutation test on per-pair metric differences.

    Under the null that the two models are exchangeable on each pair, the sign
    of each difference is arbitrary. Monte Carlo estimate with add-one
    smoothing, so the smallest reportable p is 1 / (permutations + 1).
    """
    if permutations < 1:
        raise ValueError("need at least 1 permutation")
    observed = abs(mean(diffs))
    hits = sum(
        abs(mean(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12
        for _ in range(permutations)
    )
    return (hits + 1) / (permutations + 1)


def summarize(pairs: Sequence[Pair], bootstrap_samples: int = 1000, seed: int = 7) -> list[Summary]:
    """Per-category summaries plus an overall row, categories sorted by name.

    Confidence intervals are omitted for groups smaller than
    MIN_PAIRS_FOR_CI; forced-choice accuracy is omitted when any pair in the
    group lacks scores.
    """
    rng = random.Random(seed)
    groups = sorted(_by_category(pairs).items())
    groups.append((OVERALL, list(pairs)))

    rows = []
    for category, members in groups:
        if len(members) >= MIN_PAIRS_FOR_CI:
            ci_low, ci_high = bootstrap_gap_ci(members, bootstrap_samples, rng)
        else:
            ci_low, ci_high = None, None
        rows.append(
            Summary(
                category=category,
                n_pairs=len(members),
                item_accuracy=_rate(p.item_accuracy for p in members),
                pair_consistency=_rate(p.consistent for p in members),
                consistency_gap=_gap(members),
                gap_ci_low=ci_low,
                gap_ci_high=ci_high,
                forced_choice_accuracy=_forced_choice_rate(members),
                both_accepted=_rate(p.both_accepted for p in members),
                both_rejected=_rate(p.both_rejected for p in members),
            )
        )
    return rows


def compare(
    aligned: Sequence[tuple[Pair, Pair]], permutations: int = 10000, seed: int = 7
) -> list[Comparison]:
    """Paired comparison of two models on identical pairs, with an overall row.

    Reports per-category deltas (model A minus model B) with a sign-flip
    permutation p-value for each metric. p-values are per category and not
    corrected for multiple comparisons. Forced-choice columns are omitted
    unless both models provide scores for every pair in the group.
    """
    rng = random.Random(seed)
    grouped: dict[str, list[tuple[Pair, Pair]]] = defaultdict(list)
    for a, b in aligned:
        grouped[a.category].append((a, b))
    groups = sorted(grouped.items())
    groups.append((OVERALL, list(aligned)))

    rows = []
    for category, members in groups:
        item_a = _rate(a.item_accuracy for a, _ in members)
        item_b = _rate(b.item_accuracy for _, b in members)
        cons_a = _rate(a.consistent for a, _ in members)
        cons_b = _rate(b.consistent for _, b in members)
        fc_a = _forced_choice_rate([a for a, _ in members])
        fc_b = _forced_choice_rate([b for _, b in members])
        item_diffs = [a.item_accuracy - b.item_accuracy for a, b in members]
        cons_diffs = [float(a.consistent) - float(b.consistent) for a, b in members]

        if fc_a is not None and fc_b is not None:
            fc_diffs = [
                float(a.forced_choice_correct) - float(b.forced_choice_correct)
                for a, b in members
            ]
            fc_delta = fc_a - fc_b
            fc_p = paired_permutation_p(fc_diffs, permutations, rng)
        else:
            fc_delta, fc_p = None, None

        rows.append(
            Comparison(
                category=category,
                n_pairs=len(members),
                item_accuracy_a=item_a,
                item_accuracy_b=item_b,
                item_accuracy_delta=item_a - item_b,
                item_accuracy_p=paired_permutation_p(item_diffs, permutations, rng),
                pair_consistency_a=cons_a,
                pair_consistency_b=cons_b,
                pair_consistency_delta=cons_a - cons_b,
                pair_consistency_p=paired_permutation_p(cons_diffs, permutations, rng),
                forced_choice_a=fc_a,
                forced_choice_b=fc_b,
                forced_choice_delta=fc_delta,
                forced_choice_p=fc_p,
            )
        )
    return rows
