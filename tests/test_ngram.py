import math

import pytest

from minimal_pairs.ngram import KneserNeyLM, tokenize

CORPUS = [
    "the cat sat on the mat".split(),
    "the cat ate the fish".split(),
    "a dog sat on the rug".split(),
    "the dog chased the cat".split(),
]


def fitted(order=3):
    model = KneserNeyLM(order=order)
    model.fit(CORPUS)
    return model


def test_tokenize_matches_wikitext_conventions():
    assert tokenize("The editor doesn't approve, does she?") == [
        "the", "editor", "does", "n't", "approve", ",", "does", "she", "?",
    ]
    assert tokenize("It's the dog's toy.") == ["it", "'s", "the", "dog", "'s", "toy", "."]
    assert tokenize("the <unk> was closed") == ["the", "<unk>", "was", "closed"]


@pytest.mark.parametrize("order", [2, 3])
def test_distribution_sums_to_one(order):
    model = fitted(order)
    ids = {"the": model.vocab["the"], "cat": model.vocab["cat"]}
    context = [ids["the"], ids["cat"]] if order == 3 else [ids["cat"]]
    total = sum(model._prob([*context, w]) for w in model.vocab.values())
    assert total == pytest.approx(1.0, abs=1e-9)


def test_frequent_continuation_outscores_rare_one():
    model = fitted(order=2)
    high, _ = model.logprob("the cat".split())
    low, _ = model.logprob("the rug".split())
    assert high > low  # "the cat" occurs three times, "the rug" never


def test_oov_tokens_score_as_unknown():
    model = fitted()
    seen, n = model.logprob("the zebra sat".split())
    assert n == 4  # three words plus the end symbol
    assert math.isfinite(seen)


def test_attested_word_order_outscores_scrambled():
    model = fitted()
    attested, _ = model.logprob("the cat sat on the mat".split())
    scrambled, _ = model.logprob("mat the on sat cat the".split())
    assert scrambled < attested < 0


def test_rejects_unsupported_order():
    with pytest.raises(ValueError):
        KneserNeyLM(order=4)
