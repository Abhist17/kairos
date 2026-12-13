"""Keyword matching must respect word boundaries (no network)."""

from engine.features.news_sentiment import NewsSentimentAnalyzer

score = NewsSentimentAnalyzer()._score_headline


def test_no_substring_false_positives():
    assert score("Software stocks move towards highs")[0] == 0.0
    assert score("ATM strike price analysis")[0] == 0.0


def test_de_escalation_is_not_bearish():
    assert score("Talks bring de-escalation")[0] > 0


def test_real_words_still_match():
    assert score("Markets fall as war fears grow")[0] < 0
