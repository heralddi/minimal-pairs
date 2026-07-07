# Minimal-pair contrast evaluation

A minimal pair is two sentences that differ in a single grammatical feature, one
acceptable and one not: *The keys to the cabinet are on the table.* / \**The keys
to the cabinet is on the table.* Evaluating a model on the contrast is a
stricter test than average labeling accuracy, since a model can label most
sentences correctly without telling the two members of any pair apart.

This package scores model output on minimal pairs under two protocols from the
targeted-evaluation literature, and compares two models with a paired
significance test. It has no dependencies outside the standard library: the
only statistics involved are a percentile bootstrap and a sign-flip permutation
test, each a few lines of code.

## Metrics

`score` reports, per category and overall:

- **item accuracy** — fraction of sentences whose binary acceptability
  prediction matches the label. This is the classification view of
  acceptability, as in CoLA (Warstadt et al., 2019).
- **pair consistency** — fraction of pairs where the model accepts the
  acceptable member *and* rejects the unacceptable one. A model that accepts
  everything gets 0.5 item accuracy but zero pair consistency.
- **consistency gap** — item accuracy minus pair consistency; non-negative by
  construction. The share of per-sentence accuracy that does not survive the
  controlled contrast. Reported with a 95% percentile-bootstrap interval when
  a group has at least 10 pairs; below that the interval is dominated by the
  few attainable resamples and is suppressed. The pair, not the sentence, is
  the resampling unit, since the two sentences of a pair share a frame.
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
differences (Monte Carlo with add-one smoothing; on choosing significance
tests for NLP comparisons see Dror et al., 2018). p-values are per row and not
corrected for multiple comparisons.

The shipped example is a null result by construction: model B fixes six of
model A's failed pairs and regresses on one, and the overall consistency
delta (−0.20, reported as A minus B) still gets p ≈ 0.13. With only 25 pairs,
an improvement of that size is not distinguishable from sign-flipping noise,
and category-level p-values on 5 pairs are coarser still.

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
1,000 pairs each, with `results/` holding the prediction files. The short
version: at that training scale, lexical frequency beats grammar, and no
global threshold turns the scores into usable binary judgments.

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
- Warstadt, A., Parrish, A., Liu, H., Mohananey, A., Peng, W., Wang, S.-F. &
  Bowman, S. R. (2020). BLiMP: The benchmark of linguistic minimal pairs for
  English. *TACL*, 8.
