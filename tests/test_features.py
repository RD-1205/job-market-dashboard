"""
tests/test_features.py

Pure unit tests for features.py — no model, no API, no fixtures needed.
These are the cheapest, fastest tests in the suite and should catch most
regressions in the title/location parsing logic on their own.
"""

from features import categorize_title, extract_state


class TestCategorizeTitle:
    def test_software_engineering_keywords(self):
        assert categorize_title("Senior Software Engineer") == "Software Engineering"
        assert categorize_title("Backend Developer") == "Software Engineering"
        assert categorize_title("DevOps Engineer II") == "Software Engineering"

    def test_data_science_keywords(self):
        assert categorize_title("Data Scientist") == "Data Science / ML"
        assert categorize_title("Machine Learning Engineer") == "Data Science / ML"

    def test_data_analytics_keywords(self):
        assert categorize_title("Data Analyst") == "Data Analytics"
        assert categorize_title("Business Intelligence Analyst") == "Data Analytics"

    def test_leadership_keywords(self):
        assert categorize_title("VP of Engineering") == "Leadership"
        assert categorize_title("Chief Financial Officer") == "Finance"  # "financial" wins — matched earlier in the if-chain

    def test_case_insensitive(self):
        assert categorize_title("SOFTWARE ENGINEER") == "Software Engineering"
        assert categorize_title("software engineer") == "Software Engineering"

    def test_unmatched_title_falls_back_to_other(self):
        assert categorize_title("Zookeeper") == "Other"

    def test_missing_title_falls_back_to_other(self):
        assert categorize_title(None) == "Other"
        import pandas as pd
        assert categorize_title(pd.NA) == "Other"


class TestExtractState:
    def test_extracts_two_letter_state(self):
        assert extract_state("New York, NY") == "NY"
        assert extract_state("San Francisco, CA") == "CA"

    def test_missing_location_falls_back_to_unknown(self):
        assert extract_state(None) == "Unknown"

    def test_location_without_state_falls_back_to_unknown(self):
        assert extract_state("Remote") == "Unknown"
        assert extract_state("United States") == "Unknown"

    def test_lowercase_suffix_is_not_matched(self):
        # The regex requires an uppercase two-letter code — this documents
        # that behavior rather than asserting it's necessarily ideal.
        assert extract_state("New York, ny") == "Unknown"
