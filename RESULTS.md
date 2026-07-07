# A real run: n-gram baselines on BLiMP

The `examples/` data is synthetic, so this directory-level write-up records
one real experiment: interpolated Kneser–Ney bigram and trigram models
(implemented in `minimal_pairs/ngram.py`, no dependencies), trained on
WikiText-2 (~2M tokens), scoring five BLiMP paradigms of 1,000 pairs each
(Warstadt et al., 2020). A count-based model trains in seconds on one CPU
core and is the baseline class BLiMP itself reports. Treat these numbers as a floor: BLiMP's
own 5-gram, trained on three orders of magnitude more text, reaches ~61%
forced choice overall, and GPT-2 ~82%.

## Forced-choice accuracy (raw log-probability)

| paradigm | bigram | trigram |
| --- | --- | --- |
| anaphor_number_agreement | 0.405 | 0.382 |
| determiner_noun_agreement_1 | 0.487 | 0.484 |
| distractor_agreement_relational_noun | 0.440 | 0.426 |
| npi_present_1 | 0.397 | 0.405 |
| wh_vs_that_with_gap | 0.002 | 0.027 |
| **overall** | **0.346** | **0.345** |

Full per-paradigm output, including the classification metrics, is in
`results/blimp_bigram.csv` / `results/blimp_trigram.csv` (predictions) —
run `minimal-pairs score` on either file to regenerate the summary.

## What the numbers say

**Lexical frequency, not grammar, drives the choices.** The model is below
chance precisely where the unacceptable member contains the globally more
frequent word form: *himself* over *themselves* (anaphor agreement, 0.38),
*ever* over *really* (NPI, 0.41), and most starkly *that* over *who*
(wh_vs_that_with_gap, 0.03 — the model prefers the complementizer regardless
of whether the gap makes it ungrammatical).

**Two million tokens cannot even ground adjacent concord.** Determiner–noun
agreement is the one paradigm a bigram model should get by table lookup, yet
it sits at 0.48. Inspecting items shows why: for *Raymond is selling this
sketch/sketches*, neither *this sketch* nor *this sketches* is attested in
the training data, so both back off to continuation estimates and the
following token decides — and P(*.* | *sketches*) far exceeds
P(*.* | *sketch*), rewarding the bad member.

**Calibration collapses entirely.** Binary judgments use the best possible
global threshold on per-token log-probability (fit on the evaluation data —
an oracle upper bound). That oracle still finds rejecting nearly everything
optimal: item accuracy 0.500, pair consistency 0.002, `both_rejected` 0.99.
The consistency gap of 0.498 [0.497, 0.499] is close to its maximum of 0.5 —
per-token log-probability at this scale carries ranking information but no
usable acceptability threshold, which is the dissociation the
forced-choice-vs-consistency comparison is designed to expose.

**The paired test refuses to rank the two models.** Over 5,000 pairs,
trigram vs bigram forced choice differs by −0.001 overall (p = 0.80); the
only reliable difference is wh_vs_that_with_gap (Δ = +0.025, p < 0.001),
where the trigram is merely less wrong. A 50% larger context window buys
nothing here without more data.

## Reproducing

```bash
curl -sSO https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt
mkdir -p blimp && for f in distractor_agreement_relational_noun anaphor_number_agreement \
    determiner_noun_agreement_1 npi_present_1 wh_vs_that_with_gap; do
  curl -sS -o blimp/$f.jsonl https://raw.githubusercontent.com/alexwarstadt/blimp/master/data/$f.jsonl
done
python scripts/blimp_ngram_baseline.py --corpus train.txt --order 3 --output results/blimp_trigram.csv blimp/*.jsonl
python scripts/blimp_ngram_baseline.py --corpus train.txt --order 2 --output results/blimp_bigram.csv blimp/*.jsonl
minimal-pairs compare results/blimp_trigram.csv results/blimp_bigram.csv
```

Training is deterministic; the permutation test uses its default seed. Each
model trains in about ten seconds on one core. BLiMP data is CC-BY; WikiText-2
is CC BY-SA (Merity et al., 2017).

The obvious next step is the same table for a neural LM (e.g. GPT-2 via
`transformers`), where the interesting question is not the forced-choice
score but how far behind it thresholded binary judgments lag.

## References

- Merity, S., Xiong, C., Bradbury, J. & Socher, R. (2017). Pointer sentinel
  mixture models. *ICLR*.
- Warstadt, A., Parrish, A., Liu, H., Mohananey, A., Peng, W., Wang, S.-F. &
  Bowman, S. R. (2020). BLiMP: The benchmark of linguistic minimal pairs for
  English. *TACL*, 8.
