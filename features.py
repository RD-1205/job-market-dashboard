"""
features.py

Shared feature-engineering functions used by BOTH train_model.py and the
FastAPI service (app/predictor.py).

WHY THIS FILE EXISTS:
Before, categorize_title() and the state-extraction logic lived only inside
train_model.py. If the API needed the same logic, the natural (bad) move
would be to copy-paste it into the API code. Then, six months from now,
someone tweaks the keyword list in one place and not the other, and the API
starts making predictions with different features than the model was
trained on — a silent, hard-to-debug bug.

Putting the logic in one shared module means training and serving always
agree, by construction. This is the "single source of truth" principle.
"""

import pandas as pd


def categorize_title(title):
    """
    Groups a raw job title string into one of ~11 broad categories using
    keyword matching. Job title is the strongest salary predictor, but has
    thousands of unique raw values — too sparse for a model to learn from
    directly. Bucketing into categories gives the model usable signal.
    """
    if pd.isna(title) or title is None:
        return "Other"
    t = title.lower()
    # NOTE ON ORDER: this is an if/elif chain, so whichever category is
    # checked FIRST wins when a title's keywords overlap multiple
    # categories. "engineer" (below, under Software Engineering) is a
    # substring of "Machine Learning ENGINEER" and "VP of EngineERing" —
    # if Software Engineering were checked first, generic-sounding
    # "engineer" would swallow Data Science and Leadership titles before
    # their own, more specific keywords got a chance to match. So we check
    # the more specific/less ambiguous categories first, and leave the
    # broad "software"/"engineer"/"developer" catch-all for last, right
    # before the final fallback.
    if any(k in t for k in ["data scientist", "machine learning", "ml ", "ai ", "nlp", "deep learning"]):
        return "Data Science / ML"
    if any(k in t for k in ["data analyst", "analytics", "business intelligence", "bi ", "tableau", "power bi"]):
        return "Data Analytics"
    if any(k in t for k in ["product manager", "product owner", "program manager"]):
        return "Product"
    if any(k in t for k in ["finance", "financial", "accounting", "accountant", "auditor", "cfo", "controller"]):
        return "Finance"
    if any(k in t for k in ["attorney", "lawyer", "legal", "counsel", "paralegal"]):
        return "Legal"
    if any(k in t for k in ["nurse", "physician", "doctor", "therapist", "clinical", "medical", "healthcare", "pharmacist"]):
        return "Healthcare"
    if any(k in t for k in ["marketing", "brand", "seo", "content", "social media", "copywriter"]):
        return "Marketing"
    if any(k in t for k in ["sales", "account executive", "business development", "account manager"]):
        return "Sales"
    if any(k in t for k in ["manager", "director", "vp ", "vice president", "head of", "chief", "ceo", "cto", "coo"]):
        return "Leadership"
    if any(k in t for k in ["software", "engineer", "developer", "devops", "backend", "frontend", "fullstack", "full stack", "swe", "programmer"]):
        return "Software Engineering"
    if any(k in t for k in ["designer", "ux", "ui ", "graphic", "creative"]):
        return "Design"
    return "Other"


def extract_state(location):
    """
    Pulls a US state code (e.g. "NY") off the end of a "City, ST" location
    string, e.g. "New York, NY" -> "NY". Falls back to "Unknown" when the
    location is missing or doesn't match the pattern (e.g. non-US listings).
    """
    if pd.isna(location) or location is None:
        return "Unknown"
    match = pd.Series([location]).str.extract(r",\s*([A-Z]{2})$").iloc[0, 0]
    return match if pd.notna(match) else "Unknown"


# ── Target (mean) encoding ────────────────────────────────────────────────────
#
# WHY: LabelEncoder turns a category into an arbitrary ID number based on
# alphabetical order — "Google" might become 412 and "A Tiny Startup" might
# become 3, with no relationship to what either actually pays. The model has
# no way to know 412 means "usually pays well." Target encoding instead
# replaces each category with a number that DIRECTLY represents what it's
# historically associated with: the average salary for jobs at that company
# (or in that state, job category, etc). Now "Google" becomes ~152000 and a
# small unknown company becomes ~61000 — real, ordered, meaningful numbers a
# tree model can split on productively.
#
# THE RISK: a company/category with only 1-2 postings in the training data
# would get encoded as almost exactly ITS OWN salary — the model could latch
# onto that as a near-perfect (but fake/overfit) signal. SMOOTHING fixes this
# by blending a category's own average with the overall dataset average,
# weighted by how much data backs it up: a company with 500 postings keeps
# almost all of its own average; a company with 1 posting gets pulled almost
# all the way back to the global average.


def build_target_encoding_maps(df, columns, target_col, smoothing=10):
    """
    Fits target encoding maps using ONLY the rows in `df` — this must be
    called with a TRAINING split, never the full dataset or a test split,
    or the encoding would leak test-set salary information into the model.

    Returns:
      maps: dict of {column_name: {category_value: smoothed_encoded_value}}
      global_mean: the overall average of target_col in `df`, used as the
                   fallback for any category not present in `df` (e.g. a
                   brand-new company at prediction time).
    """
    global_mean = float(df[target_col].mean())
    maps = {}
    for col in columns:
        stats = df.groupby(col)[target_col].agg(["mean", "count"])
        smoothed = (stats["mean"] * stats["count"] + global_mean * smoothing) / (stats["count"] + smoothing)
        maps[col] = smoothed.to_dict()
    return maps, global_mean


def apply_target_encoding(df, columns, maps, global_mean):
    """
    Applies previously-fit encoding maps to `df` (which can be a training
    split, a test split, or a single-row DataFrame built from an API
    request — the same function handles all three, which is exactly the
    point: training and serving apply the encoding identically).

    Any category value not seen during fitting (map.get(...) misses) falls
    back to global_mean rather than raising an error or producing NaN.
    """
    out = df.copy()
    for col in columns:
        out[col + "_salary_enc"] = out[col].map(maps[col]).fillna(global_mean)
    return out
