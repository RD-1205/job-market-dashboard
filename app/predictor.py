"""
app/predictor.py

Loads the trained artifacts ONCE at import time and exposes
predict_salary_range(), which turns raw job fields into a salary bucket.

WHAT CHANGED:
The model is no longer a single estimator over six numbers. It's a two-stage
stack - a TF-IDF text model produces class probabilities, and a gradient
boosted model consumes those probabilities alongside ~80 tabular features. So
this file now has to reproduce BOTH stages at request time, in the same order,
with the same text cleaning, or served predictions won't match training.

That's the whole reason features.py exists: every transformation applied here
is imported from there rather than reimplemented, so training and serving
cannot drift apart.
"""

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Make sure the project root (one level up from app/) is on sys.path so
# "from features import ..." works no matter how this module gets imported
# (uvicorn, pytest, a plain python -c, etc.).
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from features import (  # noqa: E402
    categorize_title,
    extract_state,
    title_flags,
    clean_text,
    strip_salary_mentions,
)

MODEL_PATH = ROOT_DIR / "salary_model.pkl"
ENCODING_MAPS_PATH = ROOT_DIR / "encoding_maps.json"
LABEL_CLASSES_PATH = ROOT_DIR / "label_classes.json"
METADATA_PATH = ROOT_DIR / "model_metadata.json"
SERVING_DEFAULTS_PATH = ROOT_DIR / "serving_defaults.json"

DEFAULT_CAT_COLUMNS = [
    "experience_level", "work_type", "state", "job_category",
    "company_name", "company_industry", "job_industry", "company_state",
]

# ── Load artifacts at import time ────────────────────────────────────────────
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"{MODEL_PATH} not found. Run `python train_model.py` first to "
        "train and save the model before starting the API."
    )

_bundle = joblib.load(MODEL_PATH)

# train_model.py now saves a dict of components rather than a bare estimator.
# The isinstance check keeps this module working with an older single-estimator
# pickle so an existing deployment doesn't hard-crash on upgrade.
if isinstance(_bundle, dict):
    model = _bundle["model"]
    text_clf = _bundle.get("text_clf")
    vectorizers = _bundle.get("vectorizers")
    classes = [str(c) for c in _bundle.get("classes", getattr(model, "classes_", []))]
    FEATURE_ORDER = list(_bundle.get("feature_order", []))
    CAT_COLUMNS = list(_bundle.get("cat_columns", DEFAULT_CAT_COLUMNS))
    SKILL_COLS = list(_bundle.get("skill_cols", []))
    BENEFIT_COLS = list(_bundle.get("benefit_cols", []))
else:
    model = _bundle
    text_clf = vectorizers = None
    classes = [str(c) for c in getattr(model, "classes_", [])]
    FEATURE_ORDER = []
    CAT_COLUMNS = DEFAULT_CAT_COLUMNS
    SKILL_COLS = BENEFIT_COLS = []

with open(ENCODING_MAPS_PATH) as f:
    _encoding_data = json.load(f)
encoding_maps = _encoding_data["maps"]
global_mean = _encoding_data["global_mean"]

with open(LABEL_CLASSES_PATH) as f:
    label_classes = json.load(f)

if METADATA_PATH.exists():
    with open(METADATA_PATH) as f:
        model_metadata = json.load(f)
else:
    model_metadata = {"model_name": type(model).__name__, "cat_columns": CAT_COLUMNS}

if not FEATURE_ORDER:
    FEATURE_ORDER = model_metadata.get("feature_order", [])

# See the long note in train_model.py: unsupplied features fall back to the
# training-set MEDIAN, not to zero. Zero is a real, informative value for most
# of these columns and using it as a stand-in for "unknown" biases every
# prediction downward.
if SERVING_DEFAULTS_PATH.exists():
    with open(SERVING_DEFAULTS_PATH) as f:
        serving_defaults = json.load(f)
else:
    serving_defaults = {}

# Kept for backwards compatibility with tests/fixtures that patch these names.
FEATURES = FEATURE_ORDER


def _encode_category(column: str, value) -> float:
    """
    Looks up a category's target-encoded value (its smoothed historical average
    salary) from the maps saved by train_model.py.

    Falls back to global_mean for anything the map doesn't recognise - a
    company, state or industry that never appeared in training. A plain dict
    lookup with a default never raises, which is what lets the API accept
    arbitrary free text without a special "Unknown" code path.
    """
    if value is None:
        return global_mean
    return encoding_maps.get(column, {}).get(str(value), global_mean)


def _text_probabilities(title, description, skills_desc):
    """
    Runs stage 1: the TF-IDF text model, producing one probability per class.
    Returns the class priors if the model was trained with --no-text, which
    keeps the feature vector the right width either way.
    """
    if text_clf is None or vectorizers is None:
        return np.full(len(classes), 1.0 / max(len(classes), 1))

    from scipy.sparse import hstack

    t = pd.Series([clean_text(title or "")])
    d = pd.Series([clean_text(strip_salary_mentions(description or ""), max_chars=2500)])
    s = pd.Series([clean_text(strip_salary_mentions(skills_desc or ""), max_chars=1200)])
    lookup = {"title": t, "title_char": t, "desc": d, "skills": s}

    # `_order` records which text blocks actually survived fitting, and in
    # what order they were stacked. Training may drop a block entirely (see
    # build_text_matrix in train_model.py - skills_desc is empty on most
    # postings), so hardcoding all four here would build a matrix of the wrong
    # width and the model would reject it.
    order = vectorizers.get("_order", ["title", "title_char", "desc", "skills"])
    X = hstack([vectorizers[name].transform(lookup[name]) for name in order]).tocsr()

    raw = text_clf.predict_proba(X)[0]
    model_classes = [str(c) for c in text_clf.classes_]
    out = np.zeros(len(classes))
    for j, cls in enumerate(classes):
        if cls in model_classes:
            out[j] = raw[model_classes.index(cls)]
    return out


def build_feature_row(
    title,
    experience_level=None,
    work_type=None,
    remote_allowed=False,
    location=None,
    company_name=None,
    description=None,
    skills_desc=None,
    company_industry=None,
    job_industry=None,
    employee_count=None,
    follower_count=None,
    views=None,
    applies=None,
):
    """
    Reproduces train_model.py's feature construction for a single request.

    Most callers supply only title/location/company, which is the point: every
    field has a defined fallback, so a sparse request still produces a valid,
    correctly-ordered vector rather than an error. The model just has less to
    go on.
    """
    job_category = categorize_title(title)
    state = extract_state(location)

    # Start from the training medians so anything the caller omits sits at the
    # centre of the training distribution rather than at zero.
    row = dict(serving_defaults)

    # Title-derived features are always computable from the request.
    row.update(title_flags(title))

    raw_categories = {
        "experience_level": experience_level or "Unknown",
        "work_type": work_type or "Unknown",
        "state": state,
        "job_category": job_category,
        "company_name": company_name or "Unknown",
        "company_industry": company_industry or "Unknown",
        "job_industry": job_industry or "Unknown",
        "company_state": state,
    }
    for col in CAT_COLUMNS:
        row[f"{col}_salary_enc"] = _encode_category(col, raw_categories.get(col))

    row["remote_allowed"] = int(bool(remote_allowed))

    # Only override the company/engagement defaults when the caller actually
    # provided a value.
    if employee_count is not None:
        row["log_employee_count"] = float(np.log1p(float(employee_count)))
        row["employee_count_missing"] = 0
    if follower_count is not None:
        row["log_follower_count"] = float(np.log1p(float(follower_count)))
        row["follower_count_missing"] = 0
    if views is not None:
        row["log_views"] = float(np.log1p(float(views)))
    if applies is not None:
        row["log_applies"] = float(np.log1p(float(applies)))
        row["applies_missing"] = 0
        row["apply_rate"] = float(min(float(applies) / max(float(views or 1), 1), 5))

    if description:
        row["desc_len"] = len(description)
        row["desc_words"] = len(description.split())
        row["desc_has_degree"] = int(
            any(w in description.lower()
                for w in ["bachelor", "master", "phd", "degree", "b.s.", "m.s."])
        )
        m = re.search(r"(\d{1,2})\+?\s*years?\s+(?:of\s+)?experience",
                      description, flags=re.IGNORECASE)
        row["desc_years_exp"] = float(m.group(1)) if m else -1.0

    text_proba = _text_probabilities(title, description, skills_desc)
    for j, cls in enumerate(classes):
        row[f"textproba_{cls}"] = float(text_proba[j])

    vector = [float(row.get(feat, 0.0)) for feat in FEATURE_ORDER]
    return vector, job_category, state


def predict_salary_range(
    title,
    experience_level=None,
    work_type=None,
    remote_allowed=False,
    location=None,
    company_name=None,
    description=None,
    skills_desc=None,
):
    """
    Returns the predicted salary bucket, the model's confidence for every
    bucket, and the derived job_category/state - so the caller can see how the
    model interpreted a free-text title and location.
    """
    vector, job_category, state = build_feature_row(
        title,
        experience_level=experience_level,
        work_type=work_type,
        remote_allowed=remote_allowed,
        location=location,
        company_name=company_name,
        description=description,
        skills_desc=skills_desc,
    )
    X = pd.DataFrame([vector], columns=FEATURE_ORDER)

    prediction = model.predict(X)[0]

    probabilities = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        probabilities = {str(c): round(float(p), 4) for c, p in zip(model.classes_, proba)}

    return {
        "predicted_salary_range": str(prediction),
        "probabilities": probabilities,
        "derived_job_category": job_category,
        "derived_state": state,
    }
