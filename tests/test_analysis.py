import pandas as pd

from src.analysis import detect_text_column, load_and_clean_dataframe, normalize_text


def test_detect_text_column_prefers_narrative():
    df = pd.DataFrame({"product": ["card"], "narrative": ["late fee"]})
    assert detect_text_column(df) == "narrative"


def test_clean_removes_empty_and_duplicate_text():
    df = pd.DataFrame({"narrative": ["refund delayed", "refund delayed", "", None]})
    cleaned = load_and_clean_dataframe(df, "narrative")
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["narrative"] == "refund delayed"


def test_normalize_text():
    assert normalize_text("Hello, WORLD!  https://example.com") == "hello world"
