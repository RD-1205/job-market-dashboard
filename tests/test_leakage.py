"""
tests/test_leakage.py

Tests for the things that would silently inflate the accuracy number if they
broke. These matter more than the usual "does it return a string" tests: a bug
here doesn't cause a failure, it causes a *better-looking* result, which is
much harder to notice and much worse to ship.
"""

import re

import numpy as np
import pandas as pd
import pytest

from features import (
    strip_salary_mentions,
    extract_seniority,
    title_flags,
    build_target_encoding_maps,
    build_oof_target_encoding,
)


class TestStripSalaryMentions:
    """
    The model reads posting descriptions. A large share of postings state
    their own salary in that text. If it isn't scrubbed, the "predictor"
    degenerates into a regex that reads the answer off the page - test
    accuracy shoots up and the number becomes meaningless.
    """

    @pytest.mark.parametrize(
        "text",
        [
            "Great role! The salary range is $120,000 - $150,000 per year.",
            "Pay: $45.50 per hour, plus benefits.",
            "Base compensation of 95000 USD annually.",
            "We offer $85k-$110k depending on experience.",
            "Total comp up to $1.2M for the right candidate.",
            "Hourly rate: 22.50/hr",
        ],
    )
    def test_removes_dollar_amounts(self, text):
        cleaned = strip_salary_mentions(text)
        assert not re.search(r"\$\s?\d", cleaned), f"currency survived: {cleaned!r}"
        assert not re.search(r"\b\d{5,6}\b", cleaned), f"bare salary survived: {cleaned!r}"

    def test_drops_the_whole_pay_sentence_not_just_the_number(self):
        # Scrubbing only the digits still leaks: "the base salary range for
        # this position is ___" tells the model a range was published at all,
        # which itself correlates with pay tier.
        text = "We build web apps. The base salary range for this role is $90,000. Apply today."
        cleaned = strip_salary_mentions(text).lower()
        assert "salary" not in cleaned
        assert "base" not in cleaned
        # ...while leaving the genuinely predictive content alone.
        assert "build web apps" in cleaned
        assert "apply today" in cleaned

    def test_keeps_non_salary_content(self):
        text = "Requires 5 years of Python and Kubernetes experience. Bachelor degree preferred."
        cleaned = strip_salary_mentions(text)
        assert "python" in cleaned.lower()
        assert "kubernetes" in cleaned.lower()
        assert "bachelor" in cleaned.lower()

    def test_handles_missing_input(self):
        assert strip_salary_mentions(None) == ""
        assert strip_salary_mentions(np.nan) == ""
        assert strip_salary_mentions("") == ""

    def test_runs_in_linear_time_on_long_input(self):
        # A previous implementation used a regex of the form
        # `[^.\n]*\b(salary|...)\b[^.\n]*` which backtracks catastrophically.
        # On an 8,000-character posting it ran for minutes. If this test
        # starts hanging, that regression is back.
        import time

        long_text = ("We are hiring an engineer with great compensation and pay " * 400)[:8000]
        start = time.time()
        strip_salary_mentions(long_text)
        assert time.time() - start < 1.0


class TestSeniority:
    """The title carries seniority; the old 12-category scheme erased it."""

    @pytest.mark.parametrize(
        "title,expected",
        [
            ("Chief Technology Officer", 7),
            ("VP of Engineering", 6),
            ("Director of Data Science", 5),
            ("Principal Software Engineer", 4),
            ("Engineering Manager", 3),
            ("Senior Backend Engineer", 2),
            ("Software Engineering Intern", 0),
            ("Software Engineer", -1),
        ],
    )
    def test_reads_level_off_title(self, title, expected):
        assert extract_seniority(title) == expected

    def test_more_senior_reading_wins_on_ambiguous_titles(self):
        # "Senior Director" contains both markers; it should resolve to the
        # higher one, not to Senior.
        assert extract_seniority("Senior Director of Sales") == 5

    def test_titles_the_old_pipeline_collapsed_are_now_distinguishable(self):
        # All three of these mapped to "Software Engineering" and were
        # therefore identical inputs to the previous model, despite spanning
        # a six-figure pay range.
        levels = [
            extract_seniority("Software Engineering Intern"),
            extract_seniority("Senior Software Engineer"),
            extract_seniority("VP of Software Engineering"),
        ]
        assert len(set(levels)) == 3
        assert levels == sorted(levels)

    def test_handles_missing_title(self):
        assert extract_seniority(None) == -1
        assert title_flags(None)["seniority"] == -1


class TestOutOfFoldTargetEncoding:
    """
    The previous pipeline fit encoding maps on the training split and then
    applied them back to those same rows, so each row's company feature was
    partly computed from its own salary. The model over-trusted that feature
    in training and met a weaker version of it at test time.
    """

    @pytest.fixture
    def frame(self):
        rng = np.random.default_rng(0)
        return pd.DataFrame({
            "company": ["A"] * 30 + ["B"] * 30 + ["C"] * 30,
            "salary": np.concatenate([
                rng.normal(150_000, 5_000, 30),
                rng.normal(90_000, 5_000, 30),
                rng.normal(50_000, 5_000, 30),
            ]),
        })

    def test_row_does_not_contribute_to_its_own_encoding(self, frame):
        # Give one company a single wild outlier. Under the old in-fold
        # encoding that row's encoded value would be dragged toward its own
        # salary. Out-of-fold, it must be computed from the other rows only,
        # so it stays near its company's normal level.
        frame.loc[0, "salary"] = 900_000

        encoded, _, _ = build_oof_target_encoding(
            frame, ["company"], "salary", smoothing=1, n_folds=5, random_state=0
        )
        outlier_encoding = encoded.loc[0, "company_salary_enc"]

        in_fold_maps, in_fold_global = build_target_encoding_maps(
            frame, ["company"], "salary", smoothing=1
        )
        in_fold_encoding = in_fold_maps["company"]["A"]

        assert outlier_encoding < in_fold_encoding
        assert outlier_encoding < 300_000

    def test_every_row_gets_an_encoding(self, frame):
        encoded, _, _ = build_oof_target_encoding(
            frame, ["company"], "salary", smoothing=10, n_folds=5, random_state=0
        )
        assert encoded["company_salary_enc"].notna().all()
        assert len(encoded) == len(frame)

    def test_returned_maps_still_cover_every_category(self, frame):
        # The maps handed back are the ones shipped to the API, so they must
        # be fit on all the training rows, not just one fold's worth.
        _, maps, global_mean = build_oof_target_encoding(
            frame, ["company"], "salary", smoothing=10, n_folds=5, random_state=0
        )
        assert set(maps["company"]) == {"A", "B", "C"}
        assert maps["company"]["A"] > maps["company"]["B"] > maps["company"]["C"]
        assert 40_000 < global_mean < 160_000
