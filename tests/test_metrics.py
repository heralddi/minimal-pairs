import random

import pytest

from minimal_pairs.data import Item, Pair, align_pairs
from minimal_pairs.metrics import (
    MAX_EXACT_NONZERO,
    OVERALL,
    compare,
    paired_permutation_p,
    summarize,
    wilson_interval,
)


def make_pair(pair_id, category="cat", good_pred=1, bad_pred=0, good_score=None, bad_score=None):
    good = Item(pair_id, category, f"good {pair_id}", 1, good_pred, good_score)
    bad = Item(pair_id, category, f"bad {pair_id}", 0, bad_pred, bad_score)
    return Pair(pair_id, category, (good, bad))


def test_always_accept_scores_half_on_items_and_zero_on_pairs():
    pairs = [make_pair(str(i), bad_pred=1) for i in range(12)]
    overall = summarize(pairs)[-1]
    assert overall.item_accuracy == 0.5
    assert overall.pair_consistency == 0.0
    assert overall.consistency_gap == 0.5
    assert overall.both_accepted == 1.0
    assert overall.both_rejected == 0.0


def test_summarize_sorts_categories_and_appends_overall():
    pairs = [make_pair("1", category="b"), make_pair("2", category="a")]
    assert [row.category for row in summarize(pairs)] == ["a", "b", OVERALL]


def test_gap_is_half_the_split_pair_rate():
    pairs = [
        make_pair("1"),  # consistent
        make_pair("2", bad_pred=1),  # both accepted
        make_pair("3", good_pred=0),  # both rejected
        make_pair("4", good_pred=0, bad_pred=1),  # both judgments reversed
    ]
    overall = summarize(pairs)[-1]
    assert overall.consistency_gap == (overall.both_accepted + overall.both_rejected) / 2 == 0.25


@pytest.mark.parametrize(
    ("successes", "n", "low", "high"),
    [(0, 20, 0.0, 0.161125), (8, 20, 0.218807, 0.613418), (20, 20, 0.838875, 1.0)],
)
def test_wilson_interval_matches_reference_values(successes, n, low, high):
    assert wilson_interval(successes, n) == pytest.approx((low, high), abs=1e-6)


def test_wilson_interval_rejects_impossible_counts():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_interval(6, 5)


def test_gap_interval_is_the_halved_wilson_interval_for_every_group():
    small = [make_pair(f"s{i}", category="small", bad_pred=1 if i < 4 else 0) for i in range(5)]
    large = [make_pair(f"l{i}", category="large", bad_pred=1 if i < 8 else 0) for i in range(20)]
    by_category = {row.category: row for row in summarize(small + large)}
    for category, split, n in [("small", 4, 5), ("large", 8, 20), (OVERALL, 12, 25)]:
        row = by_category[category]
        low, high = wilson_interval(split, n)
        assert (row.gap_ci_low, row.gap_ci_high) == pytest.approx((low / 2, high / 2))
        assert row.gap_ci_low < row.consistency_gap < row.gap_ci_high


def test_gap_interval_is_not_degenerate_when_every_pair_is_consistent():
    pairs = [make_pair(str(i)) for i in range(20)]
    overall = summarize(pairs)[-1]
    assert overall.consistency_gap == overall.gap_ci_low == 0.0
    assert overall.gap_ci_high == pytest.approx(0.161125 / 2, abs=1e-6)


def test_forced_choice_uses_strict_inequality():
    ranked = make_pair("1", good_score=-10.0, bad_score=-12.0)
    tied = make_pair("2", good_score=-10.0, bad_score=-10.0)
    reversed_ = make_pair("3", good_score=-12.0, bad_score=-10.0)
    assert ranked.forced_choice_correct is True
    assert tied.forced_choice_correct is False
    assert reversed_.forced_choice_correct is False


def test_forced_choice_accuracy_omitted_without_full_scores():
    pairs = [make_pair("1", good_score=-1.0, bad_score=-2.0), make_pair("2")]
    assert summarize(pairs)[-1].forced_choice_accuracy is None


def test_permutation_p_is_one_for_identical_models():
    p = paired_permutation_p([0.0] * 10, permutations=200, rng=random.Random(0))
    assert p == 1.0


def test_permutation_p_is_one_for_balanced_differences():
    p = paired_permutation_p([1.0, -1.0] * 6, permutations=200, rng=random.Random(0))
    assert p == 1.0


def test_permutation_p_small_for_a_consistent_advantage():
    p = paired_permutation_p([1.0] * 12, permutations=2000, rng=random.Random(0))
    assert p < 0.01


def test_permutation_p_is_exact_for_five_equal_sign_differences():
    # 2 of the 32 sign patterns are as extreme as the observed one; zero
    # differences do not change that
    for diffs in ([1.0] * 5, [1.0] * 5 + [0.0] * 20):
        for seed in (0, 1):
            p = paired_permutation_p(diffs, permutations=10, rng=random.Random(seed))
            assert p == 2 / 32


def test_permutation_p_counts_every_pattern_at_least_as_extreme():
    # six -1 and one +1: sums of absolute value 5 or 7 occur in 16 of 128 patterns
    p = paired_permutation_p([-1.0] * 6 + [1.0], permutations=10, rng=random.Random(0))
    assert p == 16 / 128


def test_permutation_p_samples_above_the_exact_limit():
    diffs = [1.0] * (MAX_EXACT_NONZERO + 1)
    p = paired_permutation_p(diffs, permutations=200, rng=random.Random(0))
    assert p == 1 / 201  # none of 200 sampled patterns is as extreme; add-one smoothing
    assert paired_permutation_p(diffs[:-1], 200, random.Random(0)) == 2 / 2**MAX_EXACT_NONZERO


def test_compare_reports_paired_deltas():
    pairs_a = [make_pair(str(i), bad_pred=1 if i < 3 else 0) for i in range(12)]
    pairs_b = [make_pair(str(i)) for i in range(12)]
    overall = compare(align_pairs(pairs_a, pairs_b), permutations=2000)[-1]
    assert overall.pair_consistency_delta == pytest.approx(-0.25)
    assert overall.item_accuracy_delta == pytest.approx(-0.125)
    # three same-sign differences: exact two-sided p is 2/8
    assert overall.pair_consistency_p == 0.25
    assert overall.forced_choice_delta is None


def test_compare_includes_forced_choice_when_both_models_have_scores():
    pairs_a = [
        make_pair(str(i), good_score=-10.0, bad_score=-9.0 if i < 4 else -12.0)
        for i in range(12)
    ]
    pairs_b = [make_pair(str(i), good_score=-10.0, bad_score=-12.0) for i in range(12)]
    overall = compare(align_pairs(pairs_a, pairs_b), permutations=2000)[-1]
    assert overall.forced_choice_a == pytest.approx(8 / 12)
    assert overall.forced_choice_b == 1.0
    assert overall.forced_choice_delta == pytest.approx(-4 / 12)
    assert overall.forced_choice_p is not None
