# Minimal-pair evaluation

Compare *The keys to the cabinet are on the table* with *The keys to the cabinet is on the table*. Does the model give the acceptable sentence a higher score? Does it accept that sentence and reject the other when it judges them separately?

The CLI reports per-sentence accuracy, pair consistency and, if you supply scores, forced-choice accuracy. It can compare two models on the same pairs. The ranking comparison follows Linzen et al. (2016) and BLiMP (Warstadt et al., 2020). The [evaluation notes](docs/evaluation.md) explain the measures and references.

## Run it

Requires Python 3.10 or later. The included CSVs contain 25 hand-written pairs and [synthetic predictions](examples/DATA.md).

```bash
python -m pip install -e .
minimal-pairs score examples/predictions_a.csv
minimal-pairs compare examples/predictions_a.csv examples/predictions_b.csv
```

Input has one row per sentence with `pair_id`, `category`, `sentence`, `label`, `prediction` and an optional `score`. Each pair has one acceptable sentence (1) and one unacceptable sentence (0). For `compare`, use the same pairs, sentences and labels in both files. Use `--output` to save the CSV report.

## BLiMP baselines

I ran Kneser–Ney bigram and trigram baselines trained on WikiText-2 on 5,000 BLiMP pairs. Both got about 34% forced-choice accuracy. With one acceptability threshold fitted per model on those pairs, both models accepted the good sentence and rejected the bad one on 0.3% of pairs. The [results and reproduction steps](RESULTS.md) also cover comparisons at the critical word.
