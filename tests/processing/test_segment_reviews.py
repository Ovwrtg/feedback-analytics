import pandas as pd
import pytest
import spacy

from feedback_analytics.processing.segment_reviews import (
    build_sentences,
    load_splitter,
    review_lines,
    segment_reviews,
    split_review,
)
from feedback_analytics.summary import read_summary

APP_ID = 1

COLUMNS = ["app_id", "recommendationid", "sentence_index", "sentence"]


@pytest.fixture(scope="module")
def rules():
    # A fast stand-in for the parser: cuts only at . ! ?
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


def review(review_id, text, **fields):
    """One row of a cleaned reviews table, with only the columns this stage reads."""
    return {
        "app_id": APP_ID,
        "recommendationid": review_id,
        "language": "english",
        "review": text,
        "no_usable_text": False,
    } | fields


def reviews_table(*rows):
    return pd.DataFrame(rows)


def test_lines_are_cut_at_line_breaks_and_lose_markup():
    review = "[h1]Pros[/h1]\n[list]\n[*] great combat\n\n[*] [b]co-op[/b]\n[/list]"
    assert review_lines(review) == ["Pros", "great combat", "co-op"]


def test_brackets_that_are_not_markup_stay():
    assert review_lines("[sic] 10/10") == ["[sic] 10/10"]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("+ great combat", "great combat"),
        ("-bad servers", "bad servers"),
        ("• co-op", "co-op"),
        ("- ... but the story is short", "... but the story is short"),
        ("-5 fps on my laptop", "-5 fps on my laptop"),
        ("co-op - with friends", "co-op - with friends"),
    ],
)
def test_list_markers_at_the_start_of_a_line_are_removed(line, expected):
    assert review_lines(line) == [expected]


def test_unticked_checklist_lines_are_dropped_and_ticks_stripped():
    review = "---{ Graphics }---\n☐ Good\n☑ Beautiful\n[☐] Bad\n- ☐ Decent\n☑Fine"
    assert review_lines(review) == ["---{ Graphics }---", "Beautiful", "Fine"]


def test_a_box_later_in_the_line_is_left_alone():
    line = "Should you buy this game: ☐ No - ☑ Yes."
    assert review_lines(line) == [line]


def test_parser_splits_lines_and_sentences():
    review = "Great combat. The story is short!\nPros\ngood co-op"
    assert split_review(review, load_splitter()) == [
        "Great combat.",
        "The story is short!",
        "Pros",
        "good co-op",
    ]


def test_commas_do_not_cut():
    sentence = "The combat is great, the story is short, and the servers are bad."
    assert split_review(sentence, load_splitter()) == [sentence]


def test_pieces_without_letters_are_dropped(rules):
    assert split_review("- - -\nGood game.\n10/10\n:)", rules) == ["Good game."]


def test_one_row_per_sentence_numbered_within_each_review(rules):
    table = reviews_table(review("1", "Good. Bad."), review("2", "Fine.\n---\nOk."))
    sentences, dropped = build_sentences(table, rules)
    assert list(sentences.columns) == COLUMNS
    assert sentences[["recommendationid", "sentence_index", "sentence"]].to_dict(
        "split"
    )["data"] == [
        ["1", 0, "Good."],
        ["1", 1, "Bad."],
        ["2", 0, "Fine."],
        ["2", 1, "Ok."],
    ]
    assert dropped["pieces_without_letters"] == 1
    assert (sentences["app_id"] == APP_ID).all()


def test_reviews_with_no_usable_text_are_left_out(rules):
    table = reviews_table(
        review("1", "Good."), review("2", "██ Fine. ██", no_usable_text=True)
    )
    sentences, _ = build_sentences(table, rules)
    assert list(sentences["recommendationid"]) == ["1"]


def test_other_languages_are_refused(rules):
    table = reviews_table(
        review("1", "Good."), review("2", "Bueno.", language="spanish")
    )
    with pytest.raises(ValueError, match="spanish"):
        build_sentences(table, rules)


def test_no_sentences_still_gives_a_table_with_the_columns(rules):
    sentences, dropped = build_sentences(reviews_table(review("1", "10/10")), rules)
    assert list(sentences.columns) == COLUMNS
    assert sentences.empty
    assert dropped["pieces_without_letters"] == 1


def test_writes_the_table_and_a_summary(tmp_path, rules):
    table = reviews_table(
        review("1", "Good. Bad.\n☐ Ugly"),
        review("2", "10/10"),
        review("3", "", no_usable_text=True),
    )
    source = tmp_path / "processed" / str(APP_ID) / "reviews.parquet"
    source.parent.mkdir(parents=True)
    table.to_parquet(source)
    output = segment_reviews(
        APP_ID, tmp_path / "processed", tmp_path / "interim", nlp=rules
    )
    assert output == tmp_path / "interim" / str(APP_ID) / "sentences.parquet"
    assert len(pd.read_parquet(output)) == 2
    summary = read_summary(output)
    assert summary["reviews"] == 3
    assert summary["skipped_no_usable_text"] == 1
    assert summary["reviews_split"] == 2
    assert summary["reviews_without_sentences"] == 1
    assert summary["sentences"] == 2
    assert summary["pieces_without_letters"] == 1
    assert summary["unticked_box_lines"] == 1
