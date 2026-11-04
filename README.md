# Minimal-pair contrast evaluation

A minimal pair is two sentences that differ in a single grammatical feature, one
acceptable and one not: *The keys to the cabinet are on the table.* / \**The keys
to the cabinet is on the table.* Evaluating a model on the contrast is a
stricter test than average labeling accuracy, since a model can label most
sentences correctly without telling the two members of any pair apart.

This package scores model output on minimal pairs under two protocols from the
targeted-evaluation literature, and compares two models with a paired
significance test. It has no dependencies outside the standard library: the
only statistics involved are a Wilson interval and a sign-flip permutation
test, each a few lines of code.

## Metrics

`score` reports, per category and overall:

- **item accuracy** — fraction of sentences whose binary acceptability
  prediction matches the label. This is the classification view of
  acceptability, as in CoLA (Warstadt, Singh & Bowman, 2019).
- **pair consistency** — fraction of pairs where the model accepts the
  acceptable member *and* rejects the unacceptable one. A model that accepts
  everything gets 0.5 item accuracy but zero pair consistency.
- **consistency gap** — item accuracy minus pair consistency; non-negative by
  construction. The share of per-sentence accuracy that does not survive the
  controlled contrast. Every pair has one acceptable and one unacceptable
  member, so a split pair, whose members get the same judgment, has exactly
  one of them right and contributes one half: the gap is (both accepted + both
  rejected) / 2 and lies in [0, 0.5]. Reported with a 95% Wilson interval on
  the split-pair proportion, halved, for every group; the pair, not the
  sentence, is the unit, since the two sentences of a pair share a frame.
- **forced-choice accuracy** — fraction of pairs where the model assigns the
  acceptable member a higher score. This is the BLiMP protocol (Warstadt et
  al., 2020): Linzen et al. (2016) introduced the probability comparison at
  the target verb, and Marvin & Linzen (2018) extended it to whole sentences.
  It is threshold-free and only needs a `score` column (e.g. sentence
  log-probability). Ties count as errors.
- **both accepted / both rejected** — the two one-sided failure modes,
  separating over-acceptance from over-rejection. A pair with both judgments
  reversed counts in neither.

When binary judgments come from thresholding the same scores, pair consistency
cannot exceed forced-choice accuracy, and the difference between the two
isolates calibration failures: pairs the model ranks correctly but places on
the same side of its acceptability threshold. Raw log-probabilities conflate
acceptability with length and lexical frequency; if that matters for your use,
normalize before writing the `score` column (see Lau et al., 2017).

## Usage

```bash
pip install -e .
minimal-pairs score examples/predictions_a.csv
minimal-pairs compare examples/predictions_a.csv examples/predictions_b.csv
```

Both subcommands write CSV to stdout, or to a file with `--output`.

Input is a CSV with one row per sentence:

| column | |
| --- | --- |
| `pair_id` | two rows per id |
| `category` | phenomenon label, used for grouping |
| `sentence` | sentence text; `compare` requires it to match across files |
| `label` | 1 = acceptable, 0 = unacceptable; each pair has one of each |
| `prediction` | the model's binary acceptability judgment |
| `score` | optional; higher = judged more acceptable; leave blank when unavailable |

## Comparing two models

`compare` aligns two prediction files over the same pairs (identical sentences
and labels are required) and reports per-category and overall deltas for each
metric, with a two-sided sign-flip permutation test on the per-pair
differences (on choosing significance tests for NLP comparisons see Dror et
al., 2018). A sign flip leaves zero differences unchanged, so with m non-zero
differences the test is exact over all 2^m sign patterns when m ≤ 20, and a
Monte Carlo estimate with add-one smoothing above that. p-values are per row
and not corrected for multiple comparisons.

The shipped example is a null result by construction: model B fixes six of
model A's failed pairs and regresses on one, and the overall consistency
delta (−0.20, reported as A minus B) still gets p = 0.125. With only 25 pairs,
an improvement of that size is not distinguishable from sign-flipping noise.
Category-level p-values on 5 pairs are coarser still: the smallest attainable
two-sided p is 2/32 = 0.0625, when all five pairs differ in the same
direction, so no category-level difference can reach 0.05.

## Example data

`examples/` contains 25 hand-constructed pairs over five phenomena: agreement
attraction, reflexive binding, NPI licensing, determiner–noun agreement, and
the that-trace effect. Design notes and the linguistic rationale for each
paradigm are in [examples/DATA.md](examples/DATA.md). The predictions and
scores are synthetic illustrations of failure profiles reported in the
literature; no model produced them.

## A real run

[RESULTS.md](RESULTS.md) applies the tool at benchmark scale: Kneser–Ney
bigram and trigram baselines (from scratch in
[`minimal_pairs/ngram.py`](src/minimal_pairs/ngram.py), still no
dependencies) trained on WikiText-2 and scored on five BLiMP paradigms of
1,000 pairs each, with `results/` holding the prediction files. Where BLiMP
marks a critical word, the run also compares log P(word | prefix), leaving out
the tokens after that word. The short version: at that training scale,
lexical frequency beats grammar even at the critical word, and no global or
per-paradigm threshold turns the scores into usable binary judgments.

## Related work

Pair consistency and forced choice follow what Warstadt et al. (2019) call
absolute and gradient minimal-pair evaluation. SyntaxGym (Hu et al., 2020)
counts an item as correct only when every surprisal inequality in its success
criterion holds, and Newman et al. (2021) separate whether a model inflects
arbitrary verbs correctly from whether its probability mass falls on
correctly inflected ones.

Whether to prompt for judgments or to compare probabilities is debated.
Dentella et al. (2023) report low accuracy and a yes-response bias in
prompted judgments, the over-acceptance that `both_accepted` counts here.
Hu et al. (2024) find that minimal-pair probability comparisons align with
human judgments, and Hu & Levy (2023) that prompting is no substitute for
them. Hu et al. (2026) argue that string probability reflects meaning as well
as grammar, so it speaks to grammaticality within minimal pairs but separates
grammatical from ungrammatical strings poorly outside them. That makes a
single global threshold the wrong test, and the calibration result in
[RESULTS.md](RESULTS.md) is an instance. Tjuatja et al. (2025) revisit the
length and frequency corrections such scores need.

## Development

```bash
pip install -e .[dev]
ruff check .
pytest
```

## References

- Linzen, T., Dupoux, E. & Goldberg, Y. (2016). Assessing the ability of LSTMs
  to learn syntax-sensitive dependencies. *TACL*, 4.
- Lau, J. H., Clark, A. & Lappin, S. (2017). Grammaticality, acceptability, and
  probability: A probabilistic view of linguistic knowledge. *Cognitive
  Science*, 41(5).
- Marvin, R. & Linzen, T. (2018). Targeted syntactic evaluation of language
  models. *EMNLP*.
- Dror, R., Baumer, G., Shlomov, S. & Reichart, R. (2018). The hitchhiker's
  guide to testing statistical significance in natural language processing.
  *ACL*.
- Warstadt, A., Singh, A. & Bowman, S. R. (2019). Neural network acceptability
  judgments. *TACL*, 7.
- Warstadt, A. et al. (2019). Investigating BERT's knowledge of language: Five
  analysis methods with NPIs. In *Proceedings of EMNLP-IJCNLP 2019*.
- Warstadt, A., Parrish, A., Liu, H., Mohananey, A., Peng, W., Wang, S.-F. &
  Bowman, S. R. (2020). BLiMP: The benchmark of linguistic minimal pairs for
  English. *TACL*, 8.
- Hu, J., Gauthier, J., Qian, P., Wilcox, E. & Levy, R. (2020). A systematic
  assessment of syntactic generalization in neural language models. In
  *Proceedings of ACL 2020*.
- Newman, B., Ang, K.-S., Gong, J. & Hewitt, J. (2021). Refining targeted
  syntactic evaluation of language models. In *Proceedings of NAACL 2021*.
- Dentella, V., Günther, F. & Leivada, E. (2023). Systematic testing of three
  Language Models reveals low language accuracy, absence of response
  stability, and a yes-response bias. *PNAS* 120(51).
- Hu, J. & Levy, R. (2023). Prompting is not a substitute for probability
  measurements in large language models. In *Proceedings of EMNLP 2023*.
- Hu, J., Mahowald, K., Lupyan, G., Ivanova, A. & Levy, R. (2024). Language
  models align with human judgments on key grammatical constructions. *PNAS*
  121.
- Tjuatja, L., Neubig, G., Linzen, T. & Hao, S. (2025). What goes into a LM
  acceptability judgment? Rethinking the impact of frequency and length. In
  *Proceedings of NAACL 2025*.
- Hu, J., Wilcox, E. G., Song, S., Mahowald, K. & Levy, R. P. (2026). What can
  string probability tell us about grammaticality? *Transactions of the ACL*
  14.
