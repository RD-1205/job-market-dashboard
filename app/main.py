"""
app/main.py

FastAPI service that wraps the trained salary-range classifier in a REST
API. This is what turns the project from "a script that prints numbers"
into a microservice — anything (a Streamlit UI, a curl command, another
backend service) can now get a prediction over HTTP instead of importing
Python code directly.

Run locally (from the project root):
    python -m uvicorn app.main:app --reload

Then open http://127.0.0.1:8000/docs — FastAPI auto-generates interactive
API docs (Swagger UI) from the Pydantic models below, so you can try
requests straight from the browser.
"""

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# We import the *module*, not individual names (i.e. not
# `from app.predictor import model_metadata`). `from x import y` copies y's
# value at import time — if a test later swaps out predictor.model_metadata
# (e.g. to test against a small fixture model instead of the real one), a
# copied-in name here would still point at the old value. Referencing
# `predictor.model_metadata` inside each function looks it up fresh on every
# call, so tests can patch the module and this code sees the patched value.
from app import predictor

app = FastAPI(
    title="Job Market Salary Predictor",
    description=(
        "Predicts a salary range bucket for a job posting based on title, "
        "experience level, work type, remote status, and location. "
        "Trained on LinkedIn job postings data."
    ),
    version="1.0.0",
)


# ── Request/response schemas ─────────────────────────────────────────────────
# Pydantic models do two jobs here: (1) they validate incoming JSON — a
# request missing `title` or sending the wrong type gets rejected with a
# clear 422 error before our code ever runs, and (2) FastAPI uses them to
# generate the interactive docs automatically.
class PredictionRequest(BaseModel):
    title: str = Field(
        ...,
        min_length=1,
        json_schema_extra={"example": "Senior Data Scientist"},
        description="Job title as it would appear in a posting.",
    )
    experience_level: Optional[str] = Field(
        default=None,
        json_schema_extra={"example": "Mid-Senior level"},
        description=f"One of: {', '.join(predictor.label_classes.get('experience_level', []))}. Unknown/omitted values fall back to 'Unknown'.",
    )
    work_type: Optional[str] = Field(
        default=None,
        json_schema_extra={"example": "FULL_TIME"},
        description=f"One of: {', '.join(predictor.label_classes.get('work_type', []))}. Unknown/omitted values fall back to 'Unknown'.",
    )
    remote_allowed: Optional[bool] = Field(
        default=False,
        description="Whether the job allows remote work.",
    )
    location: Optional[str] = Field(
        default=None,
        json_schema_extra={"example": "New York, NY"},
        description="City, State — used to derive the US state code.",
    )
    company_name: Optional[str] = Field(
        default=None,
        json_schema_extra={"example": "Google"},
        description=(
            "The hiring company's name. Not restricted to a fixed list — "
            "any company you provide is looked up against companies seen "
            "in training data; if it's not recognized (e.g. a new or very "
            "small company), the prediction falls back to the dataset-wide "
            "average rather than erroring out."
        ),
    )
    description: Optional[str] = Field(
        default=None,
        json_schema_extra={"example": "We are looking for an experienced engineer to lead..."},
        description=(
            "The full posting text. Optional, but this is the single biggest "
            "accuracy lever the API has - the text stage is worth roughly 4.6 "
            "accuracy points on the test set. Any salary figures in the text "
            "are stripped before the model sees them, so pasting a posting "
            "that already states its pay will not shortcut the prediction."
        ),
    )
    skills_desc: Optional[str] = Field(
        default=None,
        json_schema_extra={"example": "Python, SQL, distributed systems, AWS"},
        description="Free-text skill requirements, if the posting lists them separately.",
    )


class PredictionResponse(BaseModel):
    predicted_salary_range: str
    probabilities: dict
    derived_job_category: str
    derived_state: str


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["monitoring"])
def health():
    """
    Liveness check. Used by deployment platforms (e.g. Render) to confirm
    the service is up, and by our own smoke tests.
    """
    return {"status": "ok", "model": predictor.model_metadata.get("model_name", "unknown")}


@app.get("/model-info", tags=["monitoring"])
def model_info():
    """Returns model metadata: which model won the training comparison, its accuracy, and its feature list."""
    return predictor.model_metadata


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(payload: PredictionRequest):
    """
    Predicts a salary range bucket for a single job posting.

    Only `title` is required — every other field defaults to "Unknown"/False
    if omitted, since real job postings are often missing this metadata.
    """
    title = payload.title.strip()
    if not title:
        # Pydantic's min_length=1 already blocks empty strings, but this
        # guards against a string of only whitespace, e.g. "   ".
        raise HTTPException(status_code=422, detail="title must not be blank")

    result = predictor.predict_salary_range(
        title=title,
        experience_level=payload.experience_level,
        work_type=payload.work_type,
        remote_allowed=payload.remote_allowed,
        location=payload.location,
        company_name=payload.company_name,
        description=payload.description,
        skills_desc=payload.skills_desc,
    )
    return result
