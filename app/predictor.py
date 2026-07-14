"""
app/predictor.py

Loads the trained model + target-encoding maps ONCE when this module is
first imported (not on every request — that would be slow), and exposes
predict_salary_range(), which turns raw job fields into a salary bucket
prediction.

Keeping this logic separate from main.py (the FastAPI routes) means:
  - main.py only worries about HTTP concerns (request/response shapes,
    status codes).
  - This file only worries about ML concerns (encoding, prediction).
  - Both the API AND the unit tests can call predict_salary_range() directly
    without spinning up a web server.
"""

import sys
import json
from pathlib import Path

import joblib
import pandas as pd

# Make sure the project root (one level up from app/) is on sys.path so
# "from features import ..." works no matter how this module gets imported
# (uvicorn, pytest, a plain python -c, etc.). Without this, importing
# app.predictor from a different working directory would raise
# ModuleNotFoundError: No module named 'features'.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from features import categorize_title, extract_state  # noqa: E402

MODEL_PATH = ROOT_DIR / "salary_model.pkl"
ENCODING_MAPS_PATH = ROOT_DIR / "encoding_maps.json"
LABEL_CLASSES_PATH = ROOT_DIR / "label_classes.json"
METADATA_PATH = ROOT_DIR / "model_metadata.json"

DEFAULT_CAT_COLUMNS = ["experience_level", "work_type", "state", "job_category", "company_name"]
DEFAULT_FEATURES = [c + "_salary_enc" for c in DEFAULT_CAT_COLUMNS] + ["remote_allowed"]

# ── Load artifacts at import time ────────────────────────────────────────────
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"{MODEL_PATH} not found. Run `python train_model.py` first to "
        "train and save the model before starting the API."
    )

model = joblib.load(MODEL_PATH)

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
    # Older model artifacts (trained before model_metadata.json existed)
    # still work — we just have less info to report.
    model_metadata = {
        "model_name": type(model).__name__,
        "features": DEFAULT_FEATURES,
        "cat_columns": DEFAULT_CAT_COLUMNS,
    }

FEATURES = model_metadata.get("features", DEFAULT_FEATURES)
CAT_COLUMNS = model_metadata.get("cat_columns", DEFAULT_CAT_COLUMNS)


def _encode_category(column: str, value: str) -> float:
    """
    Looks up a category's target-encoded value (its smoothed historical
    average salary) from the maps saved by train_model.py.

    Falls back to global_mean for any value the map doesn't recognize —
    e.g. a company name, state, or job category that never appeared in
    training data. This is what lets the API handle brand-new input
    without crashing or needing a special "Unknown" bucket: unlike
    LabelEncoder (which raises ValueError on unseen categories), a plain
    dict lookup with .get(..., default) never fails.
    """
    if value is None:
        return global_mean
    return encoding_maps.get(column, {}).get(value, global_mean)


def build_feature_row(title, experience_level, work_type, remote_allowed, location, company_name=None):
    """
    Converts raw request fields into the exact numeric feature vector the
    model was trained on. This MUST mirror train_model.py's feature
    engineering step for step — that's why categorize_title()/extract_state()
    are imported from the shared features.py instead of redefined here.
    """
    job_category = categorize_title(title)
    state = extract_state(location)
    experience_level = experience_level or "Unknown"
    work_type = work_type or "Unknown"
    company_name = company_name or "Unknown"

    raw_values = {
        "experience_level": experience_level,
        "work_type": work_type,
        "state": state,
        "job_category": job_category,
        "company_name": company_name,
    }

    row = {f"{col}_salary_enc": _encode_category(col, raw_values[col]) for col in CAT_COLUMNS}
    row["remote_allowed"] = int(bool(remote_allowed))

    # Order matters — must match the order the model was trained on.
    feature_vector = [row[feat] for feat in FEATURES]
    return feature_vector, job_category, state


def predict_salary_range(title, experience_level=None, work_type=None, remote_allowed=False, location=None, company_name=None):
    """
    Returns the predicted salary bucket, the model's confidence for every
    possible bucket, and the derived job_category/state — so the caller can
    see exactly how the model interpreted a free-text title/location.
    """
    feature_vector, job_category, state = build_feature_row(
        title, experience_level, work_type, remote_allowed, location, company_name
    )
    # The model was trained on a pandas DataFrame with named columns
    # (see train_model.py). Passing a plain list here still works, but
    # scikit-learn warns on every single call because it can't verify the
    # column order matches — wrapping it in a one-row DataFrame with the
    # same column names silences that warning and is more explicit about
    # what each value represents.
    X = pd.DataFrame([feature_vector], columns=FEATURES)

    prediction = model.predict(X)[0]

    probabilities = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        probabilities = {cls: round(float(p), 4) for cls, p in zip(model.classes_, proba)}

    return {
        "predicted_salary_range": prediction,
        "probabilities": probabilities,
        "derived_job_category": job_category,
        "derived_state": state,
    }
