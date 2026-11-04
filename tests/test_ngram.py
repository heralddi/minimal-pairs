import math

import pytest

from minimal_pairs.ngram import EOS, KneserNeyLM, count_phrases, tokenize, wikitext_sentences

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


def test_tokenize_detaches_punctuation_and_contractions():
    assert tokenize("The editor doesn't approve, does she?") == [
        "the", "editor", "does", "n't", "approve", ",", "does", "she", "?",
    ]
    assert tokenize("It's the dog's toy.") == ["it", "'s", "the", "dog", "'s", "toy", "."]
    assert tokenize("the <unk> was closed") == ["the", "<unk>", "was", "closed"]


WIKITEXT = [
    " \n",
    " = Valkyria Chronicles III = \n",
    " \n",
    " It sold 1 @,@ 000 copies at 3 @.@ 5 dollars . It is a role @-@ playing game ! Is it ? Yes \n",
    " = = Gameplay = = \n",
    " It was released in 1994 @,@ \n",
    " The editor doesn 't approve , does she ? \n",
]


def test_wikitext_sentences_skip_headings_and_split_paragraphs():
    assert list(wikitext_sentences(WIKITEXT)) == [
        "It sold 1,000 copies at 3.5 dollars .",
        "It is a role-playing game !",
        "Is it ?",
        "Yes",
        "It was released in 1994,",
        "The editor doesn't approve , does she ?",
    ]


def test_wikitext_sentences_tokenize_like_plain_text():
    *_, sentence = wikitext_sentences(WIKITEXT)
    assert tokenize(sentence) == tokenize("The editor doesn't approve, does she?")


def test_count_phrases_counts_within_sentences():
    counts = count_phrases(CORPUS, [("the", "cat"), ("cat",), ("mat", "the"), ()])
    assert counts[("the", "cat")] == 3
    assert counts[("cat",)] == 3
    assert counts[("mat", "the")] == 0  # only across a sentence boundary
    assert counts[()] == 0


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


@pytest.mark.parametrize("order", [2, 3])
def test_word_logprob_follows_the_chain_rule(order):
    model = fitted(order)
    tokens = "the dog sat on the mat".split()
    sentence, _ = model.logprob(tokens)
    prefix, word, rest = tokens[:2], tokens[2:4], tokens[4:]
    pieces = (
        model.word_logprob([], prefix)
        + model.word_logprob(prefix, word)
        + model.word_logprob(prefix + word, [*rest, EOS])
    )
    assert pieces == pytest.approx(sentence)
    # no end-of-sentence term unless asked for
    assert model.word_logprob([], tokens) > sentence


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
