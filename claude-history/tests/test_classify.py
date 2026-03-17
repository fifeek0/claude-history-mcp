"""Tests for detect_language() and auto_name()."""

from claude_history.classify import auto_name, detect_language


def test_detect_language_polish():
    text = "Chciałbym żebyś przeanalizował ten kod i sprawdził czy jest poprawny"
    assert detect_language(text) == "pl"


def test_detect_language_english():
    text = "Please analyze this code and check if it is correct"
    assert detect_language(text) == "en"


def test_auto_name_short():
    text = "Fix the login bug"
    assert auto_name(text) == "Fix the login bug"


def test_auto_name_truncation():
    text = "This is a very long conversation title that should be truncated at a word boundary to avoid cutting words in half"
    result = auto_name(text)
    assert result.endswith("…")
    assert len(result) <= 65  # 60 chars + possible word boundary + ellipsis
    assert not result[:-1].endswith(" ")  # no trailing space before ellipsis
