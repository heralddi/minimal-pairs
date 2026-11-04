"""Interpolated Kneser-Ney n-gram language model, orders 2 and 3.

Implemented from scratch so the repo's baseline experiment (see RESULTS.md)
has no dependencies either. Smoothing follows Chen & Goodman (1999): absolute
discounting at the highest order, continuation counts below, and a final
interpolation with the uniform distribution so every vocabulary word has
nonzero probability. Out-of-vocabulary tokens map to an unknown symbol.

n-gram keys are packed into single integers (base = vocabulary size) to keep
the count tables compact enough for a few million tokens of training text.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator

_CONTRACTION = re.compile(r"'(s|re|ve|ll|d|m)\b")
_PUNCT = re.compile(r"([^\sa-z0-9'])")
_SENTENCE_END = re.compile(r"(?<= [.?!]) ")
_WIKITEXT_UNDO = ((" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), ("n 't", "n't"))

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"


def tokenize(text: str) -> list[str]:
    """Lowercase and split text, detaching punctuation and contractions.

    Contractions come apart as in the Penn Treebank ("does n't", "it 's").
    WikiText splits "it 's" the same way but writes "doesn 't", which
    wikitext_sentences rejoins, so models trained on WikiText and evaluated
    on plain text see the same tokens. A literal "<unk>" in the input
    survives as one token — it is this module's unknown symbol, and corpora
    such as WikiText contain it verbatim.
    """
    text = text.lower().replace(UNK, "\x00")
    text = text.replace("n't", " n't")
    text = _CONTRACTION.sub(r" '\1", text)
    text = _PUNCT.sub(r" \1 ", text)
    return [UNK if token == "\x00" else token for token in text.split()]


def wikitext_sentences(lines: Iterable[str]) -> Iterator[str]:
    """Split WikiText lines into sentences, skipping headings.

    WikiText stores one paragraph per line and puts section headings on lines
    of their own (" = = Gameplay = = "). Training on whole lines would take
    sentence-boundary statistics from paragraph and heading boundaries, so
    headings are dropped and each paragraph is split after the sentence-final
    tokens " . ", " ? " and " ! ". The @-@ / @,@ / @.@ escapes for hyphens and
    number separators are undone and negative contractions ("doesn 't") are
    rejoined, so the text tokenizes the way evaluation sentences do.
    """
    for line in lines:
        text = line
        for escaped, plain in _WIKITEXT_UNDO:
            text = text.replace(escaped, plain)
        text = text.strip()
        if not text or (text.startswith("= ") and text.endswith(" =")):
            continue
        yield from _SENTENCE_END.split(text)


def count_phrases(
    sentences: Iterable[list[str]], phrases: Iterable[tuple[str, ...]]
) -> Counter[tuple[str, ...]]:
    """How often each token sequence in phrases occurs within a sentence."""
    wanted = {phrase for phrase in phrases if phrase}
    lengths = {len(phrase) for phrase in wanted}
    counts: Counter[tuple[str, ...]] = Counter()
    for sentence in sentences:
        for n in lengths:
            for i in range(len(sentence) - n + 1):
                gram = tuple(sentence[i : i + n])
                if gram in wanted:
                    counts[gram] += 1
    return counts


class KneserNeyLM:
    def __init__(self, order: int = 3, discount: float = 0.75):
        if order not in (2, 3):
            raise ValueError("order must be 2 or 3")
        if not 0.0 < discount < 1.0:
            raise ValueError("discount must be in (0, 1)")
        self.order = order
        self.discount = discount
        self.vocab: dict[str, int] = {}

    def fit(self, sentences: Iterable[list[str]]) -> None:
        corpus = [sentence for sentence in sentences if sentence]
        tokens = {UNK, BOS, EOS}
        for sentence in corpus:
            tokens.update(sentence)
        self.vocab = {token: i for i, token in enumerate(sorted(tokens))}
        self._base = len(self.vocab)
        self._unk = self.vocab[UNK]
        self._bos = self.vocab[BOS]

        # Highest-order counts and, per context, total count and distinct
        # continuations (the discount mass). Lower levels use continuation
        # counts: how many distinct contexts each n-gram continues.
        self._high: Counter[int] = Counter()
        self._ctx_total: Counter[int] = Counter()
        self._ctx_distinct: Counter[int] = Counter()
        self._cont: Counter[int] = Counter()  # order-3 only: middle level
        self._cont_total: Counter[int] = Counter()
        self._cont_distinct: Counter[int] = Counter()
        self._unigram_cont: Counter[int] = Counter()
        self._bigram_types = 0

        for sentence in corpus:
            ids = [self._bos] * (self.order - 1)
            ids += [self.vocab[token] for token in sentence]
            ids.append(self.vocab[EOS])
            for i in range(self.order - 1, len(ids)):
                self._count(ids[i - self.order + 1 : i + 1])

    def _count(self, gram: list[int]) -> None:
        base = self._base
        high_key = 0
        for w in gram:
            high_key = high_key * base + w
        ctx_key = high_key // base
        new_high = high_key not in self._high
        self._high[high_key] += 1
        self._ctx_total[ctx_key] += 1
        if not new_high:
            return
        self._ctx_distinct[ctx_key] += 1

        # A new highest-order type contributes one continuation observation
        # at each lower level.
        w_last = gram[-1]
        if self.order == 3:
            mid_key = gram[1] * base + w_last
            new_mid = mid_key not in self._cont
            self._cont[mid_key] += 1
            self._cont_total[gram[1]] += 1
            if not new_mid:
                return
            self._cont_distinct[gram[1]] += 1
        self._unigram_cont[w_last] += 1
        self._bigram_types += 1

    def logprob(self, tokens: list[str]) -> tuple[float, int]:
        """Natural-log probability of a sentence and the number of predicted
        tokens (including the end symbol), for per-token normalization."""
        if not self.vocab:
            raise ValueError("model is not fitted")
        ids = [self._bos] * (self.order - 1)
        ids += [self.vocab.get(token, self._unk) for token in tokens]
        ids.append(self.vocab[EOS])
        total = 0.0
        for i in range(self.order - 1, len(ids)):
            total += math.log(self._prob(ids[i - self.order + 1 : i + 1]))
        return total, len(ids) - (self.order - 1)

    def word_logprob(self, prefix: list[str], word: list[str]) -> float:
        """Natural-log probability of the tokens of a word right after a
        sentence-initial prefix: the chain-rule sum over the word's tokens,
        with no end-of-sentence term."""
        if not self.vocab:
            raise ValueError("model is not fitted")
        ids = [self._bos] * (self.order - 1)
        ids += [self.vocab.get(token, self._unk) for token in [*prefix, *word]]
        total = 0.0
        for i in range(len(ids) - len(word), len(ids)):
            total += math.log(self._prob(ids[i - self.order + 1 : i + 1]))
        return total

    def _prob(self, gram: list[int]) -> float:
        base, d = self._base, self.discount
        high_key = 0
        for w in gram:
            high_key = high_key * base + w
        ctx_key = high_key // base
        w_last = gram[-1]

        lower = self._mid_prob(gram[1], w_last) if self.order == 3 else self._uni_prob(w_last)
        total = self._ctx_total.get(ctx_key, 0)
        if total == 0:
            return lower
        count = self._high.get(high_key, 0)
        reserved = d * self._ctx_distinct[ctx_key] / total
        return max(count - d, 0.0) / total + reserved * lower

    def _mid_prob(self, context: int, w: int) -> float:
        d = self.discount
        lower = self._uni_prob(w)
        total = self._cont_total.get(context, 0)
        if total == 0:
            return lower
        count = self._cont.get(context * self._base + w, 0)
        reserved = d * self._cont_distinct[context] / total
        return max(count - d, 0.0) / total + reserved * lower

    def _uni_prob(self, w: int) -> float:
        d = self.discount
        uniform = 1.0 / self._base
        total = self._bigram_types
        if total == 0:
            return uniform
        count = self._unigram_cont.get(w, 0)
        reserved = d * len(self._unigram_cont) / total
        return max(count - d, 0.0) / total + reserved * uniform
