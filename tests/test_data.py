import pytest

from minimal_pairs.data import Item, align_pairs, build_pairs, read_items

HEADER = "pair_id,category,sentence,label,prediction\n"


def write_csv(tmp_path, body, header=HEADER):
    path = tmp_path / "preds.csv"
    path.write_text(header + body, encoding="utf-8")
    return path


def item(pair_id="1", category="agreement", sentence="s", label=1, prediction=1, score=None):
    return Item(pair_id, category, sentence, label, prediction, score)


def test_read_items_parses_rows(tmp_path):
    rows = "1,agreement,The cats sleep.,1,1\n1,agreement,The cats sleeps.,0,0\n"
    path = write_csv(tmp_path, rows)
    items = read_items(path)
    assert len(items) == 2
    assert items[0] == Item("1", "agreement", "The cats sleep.", 1, 1, None)


def test_read_items_parses_optional_scores(tmp_path):
    path = write_csv(
        tmp_path,
        "1,agreement,a,1,1,-10.5\n1,agreement,b,0,0,-12.0\n",
        header="pair_id,category,sentence,label,prediction,score\n",
    )
    assert [i.score for i in read_items(path)] == [-10.5, -12.0]


def test_read_items_accepts_utf8_bom(tmp_path):
    path = tmp_path / "preds.csv"
    path.write_bytes(b"\xef\xbb\xbf" + (HEADER + "1,agreement,a,1,1\n").encode())
    assert read_items(path)[0].pair_id == "1"


def test_read_items_rejects_missing_columns(tmp_path):
    path = write_csv(tmp_path, "1,agreement,a\n", header="pair_id,category,sentence\n")
    with pytest.raises(ValueError, match="missing columns: label, prediction"):
        read_items(path)


def test_read_items_rejects_non_binary_label_with_line_number(tmp_path):
    path = write_csv(tmp_path, "1,agreement,a,1,1\n1,agreement,b,2,0\n")
    with pytest.raises(ValueError, match="line 3.*label"):
        read_items(path)


def test_read_items_rejects_short_row(tmp_path):
    path = write_csv(tmp_path, "1,agreement,a,1\n")
    with pytest.raises(ValueError, match="line 2"):
        read_items(path)


def test_read_items_rejects_bad_score(tmp_path):
    path = write_csv(
        tmp_path,
        "1,agreement,a,1,1,n/a\n",
        header="pair_id,category,sentence,label,prediction,score\n",
    )
    with pytest.raises(ValueError, match="score must be a number"):
        read_items(path)


def test_read_items_rejects_non_finite_score(tmp_path):
    path = write_csv(
        tmp_path,
        "1,agreement,a,1,1,nan\n",
        header="pair_id,category,sentence,label,prediction,score\n",
    )
    with pytest.raises(ValueError, match="score must be finite"):
        read_items(path)


def test_read_items_treats_blank_score_as_missing(tmp_path):
    path = write_csv(
        tmp_path,
        "1,agreement,a,1,1,-3.5\n1,agreement,b,0,0,\n",
        header="pair_id,category,sentence,label,prediction,score\n",
    )
    assert [i.score for i in read_items(path)] == [-3.5, None]


def test_read_items_rejects_empty_file(tmp_path):
    path = write_csv(tmp_path, "")
    with pytest.raises(ValueError, match="no data rows"):
        read_items(path)


def test_build_pairs_orders_acceptable_first():
    unacceptable = item(label=0, prediction=0, sentence="bad")
    acceptable = item(label=1, prediction=1, sentence="good")
    (pair,) = build_pairs([unacceptable, acceptable])
    assert pair.items == (acceptable, unacceptable)


def test_build_pairs_rejects_singleton():
    with pytest.raises(ValueError, match="expected 2 rows"):
        build_pairs([item()])


def test_build_pairs_rejects_same_labels():
    with pytest.raises(ValueError, match="one label-1 and one label-0"):
        build_pairs([item(label=1), item(label=1)])


def test_build_pairs_rejects_mixed_categories():
    with pytest.raises(ValueError, match="different categories"):
        build_pairs([item(label=1, category="a"), item(label=0, category="b")])


def test_build_pairs_rejects_identical_sentences():
    with pytest.raises(ValueError, match="identical"):
        build_pairs([item(label=1, sentence="same"), item(label=0, sentence="same")])


def make_pair_list(ids):
    items = []
    for pair_id in ids:
        items.append(item(pair_id=pair_id, label=1, sentence=f"good {pair_id}"))
        items.append(item(pair_id=pair_id, label=0, sentence=f"bad {pair_id}"))
    return build_pairs(items)


def test_align_pairs_matches_by_id():
    aligned = align_pairs(make_pair_list(["1", "2"]), make_pair_list(["1", "2"]))
    assert [(a.pair_id, b.pair_id) for a, b in aligned] == [("1", "1"), ("2", "2")]


def test_align_pairs_rejects_different_pair_sets():
    with pytest.raises(ValueError, match="different pairs"):
        align_pairs(make_pair_list(["1", "2"]), make_pair_list(["1", "3"]))


def test_align_pairs_rejects_mismatched_sentences():
    other = build_pairs(
        [
            item(pair_id="1", label=1, sentence="a different sentence"),
            item(pair_id="1", label=0, sentence="bad 1"),
        ]
    )
    with pytest.raises(ValueError, match="disagree on sentences"):
        align_pairs(make_pair_list(["1"]), other)
