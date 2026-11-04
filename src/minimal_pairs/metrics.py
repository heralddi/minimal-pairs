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
the sentence, is the independent unit in the interval and the permutation
test below.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist, mean

from minimal_pairs.data import Pair

OVERALL = "overall"

# Up to this many non-zero differences the permutation test is exact over
# every sign pattern; above it the patterns are sampled.
MAX_EXACT_NONZERO = 20

_Z95 = NormalDist().inv_cdf(0.975)


@dataclass(frozen=True)
class Summary:
    category: str
    n_pairs: int
    item_accuracy: float
    pair_consistency: float
    consistency_gap: float
    gap_ci_low: float
    gap_ci_high: float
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


def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for the binomial proportion successes / n.

    Unlike the normal-approximation interval, it stays inside [0, 1] and does
    not shrink to a point when the proportion is 0 or 1.
    """
    if n < 1:
        raise ValueError("need at least one trial")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    z2 = _Z95 * _Z95
    denominator = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denominator
    half_width = _Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    # at 0 and n successes the bounds are exactly 0 and 1; the formula misses
    # them by rounding error
    low = 0.0 if successes == 0 else center - half_width
    high = 1.0 if successes == n else center + half_width
    return low, high


def paired_permutation_p(diffs: Sequence[float], permutations: int, rng: random.Random) -> float:
    """Two-sided sign-flip permutation test on per-pair metric differences.

    Under the null that the two models are exchangeable on each pair, the sign
    of each difference is arbitrary. Zero differences do not change the
    statistic, so with m non-zero differences there are 2^m sign patterns.
    For m up to MAX_EXACT_NONZERO the p-value is exact over all of them, and
    the smallest attainable p is 2 / 2^m. Above that it is a Monte Carlo
    estimate with add-one smoothing, so the smallest reportable p is
    1 / (permutations + 1).
    """
    if permutations < 1:
        raise ValueError("need at least 1 permutation")
    observed = abs(mean(diffs))
    nonzero = [d for d in diffs if d != 0]
    if len(nonzero) <= MAX_EXACT_NONZERO:
        # Null distribution of the sum, built one difference at a time; sign
        # patterns that reach the same partial sum are counted together.
        sums: Counter[float] = Counter({0.0: 1})
        for d in nonzero:
            step: Counter[float] = Counter()
            for total, patterns in sums.items():
                step[total + d] += patterns
                step[total - d] += patterns
            sums = step
        n = len(diffs)
        hits = sum(
            patterns for total, patterns in sums.items() if abs(total) / n >= observed - 1e-12
        )
        return hits / 2 ** len(nonzero)
    hits = sum(
        abs(mean(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12
        for _ in range(permutations)
    )
    return (hits + 1) / (permutations + 1)


def summarize(pairs: Sequence[Pair]) -> list[Summary]:
    """Per-category summaries plus an overall row, categories sorted by name.

    The consistency gap is half the proportion of split pairs (both members
    accepted or both rejected), so its interval is the 95% Wilson interval for
    that proportion, halved. Forced-choice accuracy is omitted when any pair in
    the group lacks scores.
    """
    groups = sorted(_by_category(pairs).items())
    groups.append((OVERALL, list(pairs)))

    rows = []
    for category, members in groups:
        split = sum(p.both_accepted or p.both_rejected for p in members)
        ci_low, ci_high = wilson_interval(split, len(members))
        rows.append(
            Summary(
                category=category,
                n_pairs=len(members),
                item_accuracy=_rate(p.item_accuracy for p in members),
                pair_consistency=_rate(p.consistent for p in members),
                consistency_gap=_gap(members),
                gap_ci_low=ci_low / 2,
                gap_ci_high=ci_high / 2,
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
