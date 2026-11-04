# A real run: n-gram baselines on BLiMP

The `examples/` data is synthetic, so this directory-level write-up records
one real experiment: interpolated Kneser–Ney bigram and trigram models
(implemented in `minimal_pairs/ngram.py`, no dependencies), trained on the
sentences of WikiText-2 (~2M tokens, headings dropped), scoring five BLiMP
paradigms of 1,000 pairs each (Warstadt et al., 2020). A count-based model
trains in seconds on one CPU core and is the baseline class BLiMP itself
reports. Treat these numbers as a floor: BLiMP's own 5-gram, trained on
three orders of magnitude more text, reaches ~61% forced choice overall, and
GPT-2 ~82%.

## Forced-choice accuracy (raw log-probability)

| paradigm | bigram | trigram |
| --- | --- | --- |
| anaphor_number_agreement | 0.405 | 0.420 |
| determiner_noun_agreement_1 | 0.484 | 0.493 |
| distractor_agreement_relational_noun | 0.425 | 0.383 |
| npi_present_1 | 0.397 | 0.402 |
| wh_vs_that_with_gap | 0.002 | 0.027 |
| **overall** | **0.343** | **0.345** |

Full per-paradigm output, including the classification metrics, is in
`results/blimp_bigram.csv` / `results/blimp_trigram.csv` (predictions) —
run `minimal-pairs score` on either file to regenerate the summary.

In four paradigms (all but wh_vs_that_with_gap) BLiMP marks a shared prefix
and, for each sentence, the critical word that follows it. Comparing
log P(word | prefix) leaves out the tokens after that word, such as
P(*.* | *sketches*) against P(*.* | *sketch*).
`results/blimp_critical_word.csv` has both accuracies (bigram / trigram), a
paired p for their difference, and a baseline that picks whichever critical
word is more frequent in the training sentences:

| paradigm | whole sentence | critical word | more frequent word |
| --- | --- | --- | --- |
| anaphor_number_agreement | 0.405 / 0.420 | 0.422 / 0.422 | 0.393 |
| determiner_noun_agreement_1 | 0.484 / 0.493 | 0.499 / 0.499 | 0.459 |
| distractor_agreement_relational_noun | 0.425 / 0.383 | 0.380 / 0.348 | 0.444 |
| npi_present_1 | 0.397 / 0.402 | 0.395 / 0.391 | 0.417 |

Ties count as errors. At the critical word, 104 determiner–noun pairs and 53
distractor pairs tie (`critical_word_ties`), nearly all because both words are
out of vocabulary (*waitress*/*waitresses*). Scoring the critical word alone
moves no paradigm above 0.5. Three changes reach p < 0.05 (uncorrected):
anaphor agreement rises to 0.422 for the bigram, and distractor agreement
falls to 0.380 and 0.348, so there the words after the verb were helping both
models.

## What the numbers say

**Lexical frequency, not grammar, drives the choices.** At the critical
word both models choose the more frequent of the two words in 91% of anaphor
pairs and 93% of NPI pairs (`frequency_agreement`), and in most pairs that is
the unacceptable one (last column above): *himself* (417 occurrences) and
*itself* (250) outnumber *themselves* (207), which outnumbers *herself*
(113); *ever* (316) outnumbers *really* (170), *certainly* (50) and *clearly*
(55). Most starkly, *that* (14,350) outnumbers the paradigm's two wh-words,
*who* (3,027) and *what* (846), and *that the* (2,236) outnumbers *who the*
(7), so the model prefers the complementizer regardless of whether the gap
makes it ungrammatical (wh_vs_that_with_gap, 0.002 and 0.027).

**Two million tokens cannot even ground adjacent concord.** Determiner–noun
agreement is the one paradigm a bigram model should get by table lookup, yet
it sits at 0.484 and 0.493. For *Raymond is selling this sketch/sketches*,
neither *this sketch* nor *this sketches* occurs in the training sentences,
so both back off to continuation estimates, which ignore the determiner. The
following token does not decide the paradigm, although *sketches* precedes a
full stop three times and *sketch* never. Scoring the noun alone gives 0.499
(104 ties included) and picks the more frequent form in 81% of the pairs
whose two forms differ in frequency.

**Calibration collapses entirely.** Binary judgments use the best possible
global threshold on per-token log-probability (fit on the evaluation data —
an oracle upper bound). That oracle still finds rejecting nearly everything
optimal: for both models item accuracy is 0.501, pair consistency 0.003 and
`both_rejected` 0.99. The consistency gap of 0.498 (95% interval
[0.497, 0.499] bigram, [0.496, 0.498] trigram) is close to its maximum of
0.5. An oracle threshold per paradigm (`results/blimp_thresholds.csv`) lifts
overall pair consistency only to 0.034 and 0.030. Per-token log-probability
at this scale carries ranking information but no usable acceptability
threshold, which is the dissociation the forced-choice-vs-consistency
comparison is designed to expose.

**The paired test refuses to rank the two models.** Over 5,000 pairs,
trigram vs bigram forced choice differs by +0.002 overall (p = 0.54). The two
reliable differences point in opposite directions: on wh_vs_that_with_gap
(Δ = +0.025, p < 0.001) the trigram is merely less wrong, and on distractor
agreement (Δ = −0.042, p < 0.001) it is worse. A second word of context buys
nothing overall without more data.

## Reproducing

```bash
curl -sSO https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt
mkdir -p blimp && for f in distractor_agreement_relational_noun anaphor_number_agreement \
    determiner_noun_agreement_1 npi_present_1 wh_vs_that_with_gap; do
  curl -sS -o blimp/$f.jsonl https://raw.githubusercontent.com/alexwarstadt/blimp/master/data/$f.jsonl
done
python scripts/blimp_ngram_baseline.py --corpus train.txt --output-dir results blimp/*.jsonl
minimal-pairs compare results/blimp_trigram.csv results/blimp_bigram.csv
```

`python scripts/wikitext_counts.py --corpus train.txt` followed by phrases
prints the corpus counts quoted above. Training is deterministic, and the
permutation tests use fixed seeds. BLiMP data is CC-BY; WikiText-2 is CC BY-SA
(Merity et al., 2017).

The obvious next step is the same table for a neural LM (e.g. GPT-2 via
`transformers`), where the interesting question is not the forced-choice
score but how far behind it thresholded binary judgments lag.

## References

- Merity, S., Xiong, C., Bradbury, J. & Socher, R. (2017). Pointer sentinel
  mixture models. *ICLR*.
- Warstadt, A., Parrish, A., Liu, H., Mohananey, A., Peng, W., Wang, S.-F. &
  Bowman, S. R. (2020). BLiMP: The benchmark of linguistic minimal pairs for
  English. *TACL*, 8.
