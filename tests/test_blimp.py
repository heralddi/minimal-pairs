import json

import pytest

from minimal_pairs.blimp import fit_oracle_threshold, read_blimp_jsonl, write_predictions
from minimal_pairs.data import build_pairs, read_items


def write_paradigm(tmp_path, records):
    path = tmp_path / "test_paradigm.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def test_read_blimp_jsonl_yields_labeled_pairs(tmp_path):
    path = write_paradigm(
        tmp_path,
        [
            {"UID": "anaphor_number", "sentence_good": "They saw themselves.",
             "sentence_bad": "They saw himself."},
            {"UID": "anaphor_number", "sentence_good": "We trust ourselves.",
             "sentence_bad": "We trust himself."},
        ],
    )
    stimuli = read_blimp_jsonl(path)
    assert len(stimuli) == 4
    assert stimuli[0].pair_id == stimuli[1].pair_id == "anaphor_number_0"
    assert (stimuli[0].label, stimuli[1].label) == (1, 0)
    assert stimuli[2].pair_id == "anaphor_number_1"


def test_read_blimp_jsonl_keeps_metadata_and_critical_words(tmp_path):
    path = write_paradigm(
        tmp_path,
        [
            {"UID": "determiner_noun_agreement_1", "pairID": "0", "field": "morphology",
             "linguistics_term": "determiner_noun_agreement", "one_prefix_method": True,
             "sentence_good": "Raymond is selling this sketch.",
             "sentence_bad": "Raymond is selling this sketches.",
             "one_prefix_prefix": "Raymond is selling this",
             "one_prefix_word_good": "sketch", "one_prefix_word_bad": "sketches"},
            {"UID": "wh_vs_that_with_gap", "pairID": "1", "field": "syntax",
             "linguistics_term": "filler_gap_dependency", "one_prefix_method": False,
             "sentence_good": "A lady has remembered who the actors conceal.",
             "sentence_bad": "A lady has remembered that the actors conceal."},
        ],
    )
    good, bad, wh_good, wh_bad = read_blimp_jsonl(path)
    assert (good.category, good.field, good.linguistics_term, good.blimp_pair_id) == (
        "determiner_noun_agreement_1", "morphology", "determiner_noun_agreement", "0",
    )
    assert good.prefix == bad.prefix == "Raymond is selling this"
    assert (good.critical_word, bad.critical_word) == ("sketch", "sketches")
    assert (wh_good.category, wh_good.blimp_pair_id) == ("wh_vs_that_with_gap", "1")
    assert (wh_good.prefix, wh_good.critical_word, wh_bad.critical_word) == (None, None, None)


def test_read_blimp_jsonl_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="no records"):
        read_blimp_jsonl(path)


def test_oracle_threshold_separates_separable_scores():
    threshold = fit_oracle_threshold([-1.0, -2.0, -5.0, -6.0], [1, 1, 0, 0])
    assert -5.0 < threshold < -2.0


def test_oracle_threshold_handles_inseparable_scores():
    # Any threshold gets at most 2 of 4 right; the fit must not crash and the
    # all-acceptable baseline is among the optima.
    threshold = fit_oracle_threshold([-1.0, -2.0, -1.0, -2.0], [0, 1, 1, 0])
    predictions = [1 if s > threshold else 0 for s in [-1.0, -2.0, -1.0, -2.0]]
    correct = sum(p == label for p, label in zip(predictions, [0, 1, 1, 0], strict=True))
    assert correct == 2


def test_written_predictions_round_trip_through_the_scorer(tmp_path):
    paradigm = write_paradigm(
        tmp_path,
        [{"UID": "u", "sentence_good": "good one", "sentence_bad": "bad one"}],
    )
    stimuli = read_blimp_jsonl(paradigm)
    scores = {"good one": -10.0, "bad one": -12.0}
    normalized = {"good one": -3.3, "bad one": -4.0}
    output = tmp_path / "out.csv"
    write_predictions(stimuli, scores, normalized, threshold=-3.6, output=output)

    pairs = build_pairs(read_items(output))
    assert len(pairs) == 1
    assert pairs[0].consistent
    assert pairs[0].forced_choice_correct
