"""
tests/conftest.py

Shared pytest fixtures.

WHY WE DON'T TEST AGAINST THE REAL salary_model.pkl:
The real model is trained on ~100K real job postings and requires a
PostgreSQL database to regenerate. Good unit tests should be fast,
deterministic, and runnable by anyone (including a CI pipeline) without a
database connection. So instead of loading the real pickle files, this
fixture builds a tiny throwaway model + target-encoding maps on a handful
of synthetic rows with the *same schema* the real pipeline uses, and
monkeypatches app.predictor's module-level globals to point at it.
"""

import random

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from app import predictor
from features import build_target_encoding_maps, apply_target_encoding

CAT_COLUMNS = ["experience_level", "work_type", "state", "job_category", "company_name"]

# The real model is a two-stage stack, so the fixture has to mirror that shape
# or it wouldn't be testing the code path that actually ships. The text stage
# itself is left out (text_clf=None makes predictor fall back to class priors,
# which is a real supported path used when training with --no-text) but the
# textproba_ columns still have to be present and in the right position,
# because build_feature_row assembles the vector by FEATURE_ORDER.
TITLE_FLAG_FEATURES = [
    "seniority", "title_len", "title_words", "is_hourly_role", "is_premium_role",
    "is_intern", "is_part_time_title", "is_remote_title", "has_roman_numeral",
]
SALARY_BUCKETS = ["High ($80-120K)", "Under $80K", "Very High (>$120K)"]
FEATURES = (
    [c + "_salary_enc" for c in CAT_COLUMNS]
    + ["remote_allowed"]
    + TITLE_FLAG_FEATURES
    + [f"textproba_{c}" for c in SALARY_BUCKETS]
)

EXPERIENCE_LEVELS = ["Entry level", "Mid-Senior level", "Executive", "Unknown"]
WORK_TYPES = ["FULL_TIME", "CONTRACT", "INTERNSHIP", "Unknown"]
STATES = ["NY", "CA", "TX", "Unknown"]
JOB_CATEGORIES = ["Software Engineering", "Data Science / ML", "Sales", "Other"]
COMPANIES = ["Big Tech Co", "Mid Finance Co", "Small Retail Co", "Unknown"]

# Rough "base pay" per company/category so the synthetic salaries aren't
# pure noise — this lets tests assert things like "a Big Tech Co posting
# should predict a higher bucket than a Small Retail Co posting."
COMPANY_BASE = {"Big Tech Co": 140000, "Mid Finance Co": 95000, "Small Retail Co": 45000, "Unknown": 70000}
CATEGORY_BASE = {"Software Engineering": 20000, "Data Science / ML": 25000, "Sales": 0, "Other": -10000}


def _make_synthetic_dataset(n=200):
    rng = random.Random(42)
    rows = []
    for _ in range(n):
        exp = rng.choice(EXPERIENCE_LEVELS)
        wt = rng.choice(WORK_TYPES)
        state = rng.choice(STATES)
        cat = rng.choice(JOB_CATEGORIES)
        company = rng.choice(COMPANIES)
        remote = rng.choice([0, 1])

        avg_salary = COMPANY_BASE[company] + CATEGORY_BASE[cat] + rng.randint(-5000, 5000)
        if avg_salary < 80000:
            bucket = "Under $80K"
        elif avg_salary < 120000:
            bucket = "High ($80-120K)"
        else:
            bucket = "Very High (>$120K)"

        rows.append(
            {
                "experience_level": exp,
                "work_type": wt,
                "state": state,
                "job_category": cat,
                "company_name": company,
                "remote_allowed": remote,
                "avg_salary": avg_salary,
                "salary_range": bucket,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def fixture_model(monkeypatch):
    """
    Builds a tiny model + target-encoding maps, then monkeypatches
    app.predictor's globals so predictor.predict_salary_range() (and
    therefore the API) uses this fixture instead of the real
    salary_model.pkl / encoding_maps.json.

    `monkeypatch` is a built-in pytest fixture that automatically undoes
    every change it makes at the end of the test — so this never leaks
    into other tests, even if this test fails partway through.
    """
    df = _make_synthetic_dataset()
    y = df["salary_range"]

    encoding_maps, global_mean = build_target_encoding_maps(df, CAT_COLUMNS, "avg_salary", smoothing=10)
    df_enc = apply_target_encoding(df, CAT_COLUMNS, encoding_maps, global_mean)

    # Title flags and text probabilities, added so the fixture's feature matrix
    # has the same columns the real model expects.
    for col in TITLE_FLAG_FEATURES:
        df_enc[col] = 0
    for bucket in SALARY_BUCKETS:
        df_enc[f"textproba_{bucket}"] = 1.0 / len(SALARY_BUCKETS)

    model = RandomForestClassifier(n_estimators=30, random_state=42)
    model.fit(df_enc[FEATURES], y)

    label_classes = {col: sorted(df[col].unique().tolist()) for col in CAT_COLUMNS if col != "company_name"}
    model_metadata = {
        "model_name": "RandomForest (test fixture)",
        "features": FEATURES,
        "feature_order": FEATURES,
        "cat_columns": CAT_COLUMNS,
        "test_accuracy": 1.0,
    }

    # Serving defaults: the real pipeline saves training-set medians so an
    # omitted field lands mid-distribution rather than at zero. The fixture
    # supplies the same thing, so tests exercise that code path too.
    serving_defaults = {col: 0.0 for col in FEATURES}

    monkeypatch.setattr(predictor, "model", model)
    monkeypatch.setattr(predictor, "encoding_maps", encoding_maps)
    monkeypatch.setattr(predictor, "global_mean", global_mean)
    monkeypatch.setattr(predictor, "label_classes", label_classes)
    monkeypatch.setattr(predictor, "model_metadata", model_metadata)
    monkeypatch.setattr(predictor, "FEATURES", FEATURES)
    monkeypatch.setattr(predictor, "FEATURE_ORDER", FEATURES)
    monkeypatch.setattr(predictor, "CAT_COLUMNS", CAT_COLUMNS)
    monkeypatch.setattr(predictor, "serving_defaults", serving_defaults)
    monkeypatch.setattr(predictor, "classes", SALARY_BUCKETS)
    monkeypatch.setattr(predictor, "SKILL_COLS", [])
    monkeypatch.setattr(predictor, "BENEFIT_COLS", [])
    # text_clf=None makes _text_probabilities fall back to uniform class
    # priors - a real supported path (it's what a --no-text model does), so
    # the tests don't need a pickled TF-IDF vectorizer to run.
    monkeypatch.setattr(predictor, "text_clf", None)
    monkeypatch.setattr(predictor, "vectorizers", None)

    return {
        "model": model,
        "encoding_maps": encoding_maps,
        "global_mean": global_mean,
        "label_classes": label_classes,
        "model_metadata": model_metadata,
    }
