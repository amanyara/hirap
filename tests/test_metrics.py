"""Tests for HiRAP metrics utilities."""

import pytest

from hirap.utils.metrics import (
    compute_em,
    compute_f1,
    compute_em_max,
    compute_f1_max,
    compute_rouge_l,
    discretize_value,
    discretize_consistency,
    normalize_answer,
)


class TestNormalizeAnswer:
    def test_lowercase(self):
        assert normalize_answer("Hello World") == "hello world"

    def test_remove_articles(self):
        assert normalize_answer("the cat") == "cat"
        assert normalize_answer("a dog") == "dog"

    def test_remove_punctuation(self):
        assert normalize_answer("hello, world!") == "hello world"

    def test_whitespace(self):
        assert normalize_answer("  hello   world  ") == "hello world"


class TestExactMatch:
    def test_exact(self):
        assert compute_em("Paris", "Paris") == 1.0

    def test_case_insensitive(self):
        assert compute_em("paris", "Paris") == 1.0

    def test_no_match(self):
        assert compute_em("London", "Paris") == 0.0

    def test_with_articles(self):
        assert compute_em("the Eiffel Tower", "Eiffel Tower") == 1.0


class TestF1:
    def test_perfect(self):
        assert compute_f1("the answer is Paris", "the answer is Paris") == 1.0

    def test_partial(self):
        f1 = compute_f1("Paris France", "Paris")
        assert 0 < f1 < 1

    def test_no_overlap(self):
        assert compute_f1("London", "Paris") == 0.0


class TestRougeL:
    def test_identical(self):
        assert compute_rouge_l("hello world", "hello world") == 1.0

    def test_empty(self):
        assert compute_rouge_l("", "hello") == 0.0

    def test_partial(self):
        score = compute_rouge_l("the cat sat", "the cat")
        assert 0 < score <= 1.0


class TestDiscretize:
    def test_low(self):
        assert discretize_value(0.1) == "low"

    def test_medium(self):
        assert discretize_value(0.5) == "medium"

    def test_high(self):
        assert discretize_value(0.9) == "high"

    def test_consistency_contradictory(self):
        assert discretize_consistency(-0.5) == "contradictory"

    def test_consistency_mixed(self):
        assert discretize_consistency(0.0) == "mixed"

    def test_consistency_consistent(self):
        assert discretize_consistency(0.8) == "consistent"


class TestMaxMetrics:
    def test_em_max(self):
        assert compute_em_max("Paris", ["Paris", "paris", "PARIS"]) == 1.0

    def test_em_max_no_match(self):
        assert compute_em_max("London", ["Paris", "Berlin"]) == 0.0

    def test_f1_max(self):
        score = compute_f1_max("Paris France", ["Paris", "Berlin"])
        assert score > 0
