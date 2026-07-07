import csv
import io
from pathlib import Path

import pytest

from minimal_pairs.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def run_cli(capsys, *args):
    main(list(args))
    return list(csv.DictReader(io.StringIO(capsys.readouterr().out)))


def test_score_example_a(capsys):
    rows = run_cli(capsys, "score", str(EXAMPLES / "predictions_a.csv"))
    by_category = {row["category"]: row for row in rows}

    overall = by_category["overall"]
    assert overall["n_pairs"] == "25"
    assert overall["item_accuracy"] == "0.840"
    assert overall["pair_consistency"] == "0.680"
    assert overall["consistency_gap"] == "0.160"
    assert overall["forced_choice_accuracy"] == "0.760"
    assert overall["both_accepted"] == "0.280"
    assert overall["both_rejected"] == "0.040"
    assert overall["gap_ci_low"] != ""

    that_trace = by_category["that_trace"]
    assert that_trace["pair_consistency"] == "0.200"
    assert that_trace["forced_choice_accuracy"] == "0.400"
    assert that_trace["gap_ci_low"] == ""  # only 5 pairs, no interval

    # rate columns stay float-formatted even when a group is at 0 or 1
    perfect = by_category["determiner_noun_agreement"]
    assert perfect["pair_consistency"] == "1.000"
    assert perfect["both_rejected"] == "0.000"


def test_score_writes_output_file(tmp_path, capsys):
    out = tmp_path / "summary.csv"
    main(["score", str(EXAMPLES / "predictions_a.csv"), "--output", str(out)])
    assert capsys.readouterr().out == ""
    rows = list(csv.DictReader(out.open()))
    assert rows[-1]["category"] == "overall"


def test_compare_examples(capsys):
    rows = run_cli(
        capsys,
        "compare",
        str(EXAMPLES / "predictions_a.csv"),
        str(EXAMPLES / "predictions_b.csv"),
    )
    overall = {row["category"]: row for row in rows}["overall"]
    assert overall["pair_consistency_delta"] == "-0.200"
    assert overall["forced_choice_delta"] == "-0.160"
    # six fixes against one regression on 25 pairs: exact two-sided p is 0.125
    assert 0.10 < float(overall["pair_consistency_p"]) < 0.16


def test_displayed_deltas_match_displayed_operands(tmp_path, capsys):
    # 2/1000 vs 3/1000 consistency: the true delta rounds to 0.000 while the
    # displayed operands round to 0.002 and 0.003; the displayed delta must
    # agree with the displayed operands.
    rows_a, rows_b = [], []
    for i in range(1000):
        good_pred_a = 1 if i < 2 else 0
        good_pred_b = 1 if i < 3 else 0
        rows_a.append(f"{i},c,good {i},1,{good_pred_a}\n{i},c,bad {i},0,0\n")
        rows_b.append(f"{i},c,good {i},1,{good_pred_b}\n{i},c,bad {i},0,0\n")
    file_a, file_b = tmp_path / "a.csv", tmp_path / "b.csv"
    header = "pair_id,category,sentence,label,prediction\n"
    file_a.write_text(header + "".join(rows_a))
    file_b.write_text(header + "".join(rows_b))

    rows = run_cli(capsys, "compare", str(file_a), str(file_b), "--permutations", "200")
    overall = rows[-1]
    assert overall["pair_consistency_a"] == "0.002"
    assert overall["pair_consistency_b"] == "0.003"
    assert overall["pair_consistency_delta"] == "-0.001"


def test_bad_input_exits_with_message(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("pair_id,category,sentence,label,prediction\n1,c,s,3,1\n")
    with pytest.raises(SystemExit, match="error: .*label"):
        main(["score", str(bad)])


def test_missing_file_exits_with_message(tmp_path):
    with pytest.raises(SystemExit, match="error:"):
        main(["score", str(tmp_path / "nope.csv")])
