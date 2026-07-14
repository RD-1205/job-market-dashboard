"""
tests/test_predictor.py

Tests the prediction logic directly (no HTTP layer involved), using the
`fixture_model` fixture from conftest.py so these tests don't depend on the
real trained model.
"""

import pytest

from app import predictor


class TestEncodeCategory:
    def test_known_category_returns_its_encoded_value(self, fixture_model):
        known_value = list(predictor.encoding_maps["company_name"].keys())[0]
        expected = predictor.encoding_maps["company_name"][known_value]
        assert predictor._encode_category("company_name", known_value) == expected

    def test_unknown_category_falls_back_to_global_mean(self, fixture_model):
        # A plain dict lookup with no fallback would return None (or raise
        # KeyError) for a value never seen during training. _encode_category
        # must fall back to global_mean instead, so an unrecognized company
        # name never crashes the request.
        result = predictor._encode_category("company_name", "A Company That Does Not Exist")
        assert result == predictor.global_mean

    def test_none_value_falls_back_to_global_mean(self, fixture_model):
        assert predictor._encode_category("state", None) == predictor.global_mean

    def test_big_company_encodes_higher_than_small_company(self, fixture_model):
        # The fixture's synthetic data was built so "Big Tech Co" pays more
        # than "Small Retail Co" (see conftest.py's COMPANY_BASE). If target
        # encoding is working, that should show up as a higher encoded
        # number for the bigger payer.
        big = predictor._encode_category("company_name", "Big Tech Co")
        small = predictor._encode_category("company_name", "Small Retail Co")
        assert big > small


class TestBuildFeatureRow:
    def test_returns_correct_number_of_features(self, fixture_model):
        row, job_category, state = predictor.build_feature_row(
            title="Data Scientist",
            experience_level="Mid-Senior level",
            work_type="FULL_TIME",
            remote_allowed=True,
            location="New York, NY",
            company_name="Big Tech Co",
        )
        assert len(row) == len(predictor.FEATURES)
        assert all(isinstance(v, (int, float)) for v in row)

    def test_derives_job_category_from_title(self, fixture_model):
        _, job_category, _ = predictor.build_feature_row(
            title="Senior Data Scientist", experience_level=None,
            work_type=None, remote_allowed=False, location=None,
        )
        assert job_category == "Data Science / ML"

    def test_derives_state_from_location(self, fixture_model):
        _, _, state = predictor.build_feature_row(
            title="Analyst", experience_level=None, work_type=None,
            remote_allowed=False, location="Austin, TX",
        )
        assert state == "TX"

    def test_missing_optional_fields_default_to_unknown(self, fixture_model):
        # None values (experience_level/work_type/company_name) should not
        # crash — they should fall back to the "Unknown" category, which
        # then gets encoded (or falls back to global_mean if "Unknown"
        # itself wasn't in training data).
        row, _, state = predictor.build_feature_row(
            title="Engineer", experience_level=None, work_type=None,
            remote_allowed=False, location=None, company_name=None,
        )
        assert len(row) == len(predictor.FEATURES)
        assert state == "Unknown"


class TestPredictSalaryRange:
    def test_returns_a_valid_bucket(self, fixture_model):
        result = predictor.predict_salary_range(
            title="Software Engineer", experience_level="Entry level",
            work_type="FULL_TIME", remote_allowed=False, location="Austin, TX",
            company_name="Small Retail Co",
        )
        assert result["predicted_salary_range"] in predictor.model.classes_

    def test_probabilities_sum_to_roughly_one(self, fixture_model):
        result = predictor.predict_salary_range(
            title="Data Scientist", experience_level="Mid-Senior level",
            work_type="FULL_TIME", remote_allowed=True, location="New York, NY",
            company_name="Big Tech Co",
        )
        total = sum(result["probabilities"].values())
        # Each probability is rounded to 4 decimals before being returned
        # (see predictor.predict_salary_range), so with N classes the sum
        # can be off from 1.0 by up to N * 0.00005 due to rounding alone —
        # abs=1e-3 comfortably covers that without masking a real bug.
        assert total == pytest.approx(1.0, abs=1e-3)

    def test_response_includes_derived_fields(self, fixture_model):
        # Note: derived_state reflects the raw regex extraction (extract_state),
        # not the encoding fallback — "IL" is a valid two-letter state code
        # even though it wasn't one of the fixture's training states. The
        # global-mean fallback (tested above) only affects what number feeds
        # into the model, not this human-readable field.
        result = predictor.predict_salary_range(
            title="Data Analyst", experience_level=None, work_type=None,
            remote_allowed=False, location="Chicago, IL",
        )
        assert result["derived_job_category"] == "Data Analytics"
        assert result["derived_state"] == "IL"

    def test_unrecognized_company_does_not_crash(self, fixture_model):
        # This is the whole point of target encoding over LabelEncoder:
        # a brand-new company name should gracefully fall back to the
        # dataset average rather than raising an error.
        result = predictor.predict_salary_range(
            title="Engineer", company_name="A Totally New Startup Nobody Has Heard Of",
        )
        assert result["predicted_salary_range"] in predictor.model.classes_
