import random

import pytest

from minimal_pairs.data import Item, Pair, align_pairs
from minimal_pairs.metrics import (
    MIN_PAIRS_FOR_CI,
    OVERALL,
    bootstrap_gap_ci,
    compare,
    paired_permutation_p,
    summarize,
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


def test_summarize_is_deterministic_for_a_seed():
    pairs = [make_pair(str(i), bad_pred=i % 2) for i in range(15)]
    assert summarize(pairs, seed=11) == summarize(pairs, seed=11)


def test_ci_suppressed_below_min_pairs():
    small = [make_pair(str(i), category="small") for i in range(MIN_PAIRS_FOR_CI - 1)]
    large = [
        make_pair(str(i), category="large", bad_pred=i % 2)
        for i in range(100, 100 + MIN_PAIRS_FOR_CI)
    ]
    by_category = {row.category: row for row in summarize(small + large)}
    assert by_category["small"].gap_ci_low is None
    assert by_category["large"].gap_ci_low is not None
    assert by_category[OVERALL].gap_ci_low is not None


def test_bootstrap_ci_brackets_the_gap():
    pairs = [make_pair(str(i), bad_pred=1 if i < 8 else 0) for i in range(20)]
    gap = 8 / 20 * 0.5
    low, high = bootstrap_gap_ci(pairs, samples=500, rng=random.Random(3))
    assert low <= gap <= high
    assert low > 0.0


def test_bootstrap_ci_is_degenerate_when_every_pair_is_consistent():
    pairs = [make_pair(str(i)) for i in range(20)]
    assert bootstrap_gap_ci(pairs, samples=100, rng=random.Random(0)) == (0.0, 0.0)


def test_bootstrap_rejects_too_few_samples():
    with pytest.raises(ValueError):
        bootstrap_gap_ci([make_pair("1")], samples=50, rng=random.Random(0))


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


def test_compare_reports_paired_deltas():
    pairs_a = [make_pair(str(i), bad_pred=1 if i < 3 else 0) for i in range(12)]
    pairs_b = [make_pair(str(i)) for i in range(12)]
    overall = compare(align_pairs(pairs_a, pairs_b), permutations=2000)[-1]
    assert overall.pair_consistency_delta == pytest.approx(-0.25)
    assert overall.item_accuracy_delta == pytest.approx(-0.125)
    # three same-sign differences: exact two-sided p is 0.25
    assert 0.15 < overall.pair_consistency_p < 0.35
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
