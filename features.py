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

import re

import numpy as np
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


# ══════════════════════════════════════════════════════════════════════════════
# EVERYTHING BELOW IS NEW - the push from ~55% to 70%+
# ══════════════════════════════════════════════════════════════════════════════
#
# The honest diagnosis of why the model plateaued at 55%: it was being handed
# six numbers, five of which were group averages. categorize_title() in
# particular was destroying the single most predictive column in the dataset -
# it maps "Software Engineering Intern", "Staff Software Engineer" and "VP of
# Software Engineering" onto the same value. Those three jobs span a $150K
# range. No amount of model tuning recovers information that the features
# already threw away.
#
# So the fixes below are about keeping information, not about better models:
#   1. read seniority off the title instead of erasing it
#   2. use the title and description text directly, not a 12-way bucket
#   3. fix the target-encoding leak that was inflating the company feature
# ──────────────────────────────────────────────────────────────────────────────


# ── 1. Seniority, read directly off the title ─────────────────────────────────
#
# Ordered lowest to highest. We scan from the TOP of the seniority scale down,
# so "Senior Director" resolves to Director rather than Senior, and so a title
# containing both "Junior" and "Manager" lands on the more senior reading.
SENIORITY_PATTERNS = [
    (7, r"\b(chief|cxo|ceo|cto|cfo|coo|ciso|president|founder|partner)\b"),
    (6, r"\b(evp|svp|vp|vice president|head of)\b"),
    (5, r"\b(director|dir\.)\b"),
    (4, r"\b(principal|staff|distinguished|fellow|architect)\b"),
    (3, r"\b(manager|mgr|supervisor|lead|team lead|foreman)\b"),
    (2, r"\b(senior|sr\.?|iii|iv)\b"),
    (1, r"\b(mid|ii|associate)\b"),
    (0, r"\b(junior|jr\.?|entry|graduate|trainee|apprentice|intern|internship)\b"),
]

# Words that reliably mark a role as hourly/support/frontline. These are the
# strongest single predictor of the "Under $80K" bucket and were invisible to
# the old 12-category scheme, which swept most of them into "Other".
HOURLY_ROLE_WORDS = [
    "assistant", "clerk", "cashier", "receptionist", "server", "driver",
    "warehouse", "janitor", "custodian", "cook", "barista", "host",
    "attendant", "aide", "caregiver", "technician", "helper", "laborer",
    "crew", "stocker", "greeter", "dishwasher", "housekeep", "security guard",
]

# Words that mark high-paying specialisations regardless of job family.
PREMIUM_ROLE_WORDS = [
    "machine learning", "artificial intelligence", "deep learning", "quant",
    "physician", "surgeon", "anesthesiolog", "radiolog", "psychiatr",
    "attorney", "counsel", "actuar", "cloud", "kubernetes", "distributed",
    "security engineer", "site reliability", "platform engineer", "compiler",
    "cryptograph", "blockchain", "solutions architect", "nurse practitioner",
]


def extract_seniority(title):
    """
    Returns an ordinal 0-7 seniority score, or -1 when the title says nothing
    about level. Ordinal (not one-hot) because the levels are genuinely
    ordered and tree models can split an ordinal cleanly with one cut.
    """
    if pd.isna(title) or title is None:
        return -1
    t = str(title).lower()
    for score, pattern in SENIORITY_PATTERNS:
        if re.search(pattern, t):
            return score
    return -1


def title_flags(title):
    """
    A handful of binary/numeric title signals that survive the trip from
    training into the API unchanged. Deliberately small and hand-checkable -
    the heavy lifting on title text is done by TF-IDF in train_model.py; these
    exist so the tree model gets a few crisp, high-signal splits it can use
    without going through the text pipeline.
    """
    t = "" if (pd.isna(title) or title is None) else str(title).lower()
    return {
        "seniority": extract_seniority(t),
        "title_len": len(t),
        "title_words": len(t.split()),
        "is_hourly_role": int(any(w in t for w in HOURLY_ROLE_WORDS)),
        "is_premium_role": int(any(w in t for w in PREMIUM_ROLE_WORDS)),
        "is_intern": int(bool(re.search(r"\b(intern|internship|co-?op)\b", t))),
        "is_part_time_title": int(bool(re.search(r"\b(part[- ]time|prn|per diem|seasonal)\b", t))),
        "is_remote_title": int(bool(re.search(r"\b(remote|work from home|wfh|virtual)\b", t))),
        "has_roman_numeral": int(bool(re.search(r"\b(i{1,3}|iv|v)\b", t))),
    }


# ── 2. Description text, with the answer scrubbed out ─────────────────────────
#
# CRITICAL: a large fraction of postings state the salary inside the
# description ("Pay range: $120,000 - $150,000 annually"). Feeding raw
# description text to a TF-IDF model means the model can just read the answer
# off the page. Test accuracy would jump to something like 85% and the number
# would be worthless - at that point it isn't a salary predictor, it's a
# regex with extra steps.
#
# So we strip every currency amount, every bare number that looks like money,
# and the words immediately around them, BEFORE vectorising. What's left is
# the part we actually want: seniority language, required experience,
# technologies, benefits, tone.

_MONEY_PATTERNS = [
    r"\$\s?\d[\d,\.]*\s?(k|m|thousand|million)?",     # $120,000  $120k  $1.2M
    r"\b\d{2,3}\s?[,\.]?\s?\d{3}\s?(usd|dollars?|per year|annually|/yr|/year)",
    r"\b\d{1,3}\s?k\b",                                # 120k
    r"\b\d{1,3}(\.\d+)?\s?(usd|dollars?)?\s?(per|/)\s?(hour|hr|year|yr|annum|month|mo|week|wk)",
    r"\b(usd|eur|gbp|cad)\s?\d[\d,\.]*",
    r"\b\d{5,6}\b",                                    # bare 120000
]
_MONEY_RE = re.compile("|".join(_MONEY_PATTERNS), flags=re.IGNORECASE)

# Words that mark a sentence as being about pay. Any sentence containing one
# gets dropped whole, because "the base salary range for this position is"
# with the number scrubbed out still leaks: it tells the model a range was
# published at all, which itself correlates with pay tier.
_PAY_WORDS = re.compile(
    r"\b(salary|salaries|compensation|pay|paid|payrate|wage|wages|stipend|"
    r"hourly rate|per hour|per year|annually|base pay|total comp|remuneration|"
    r"earn|earning|earnings)\b",
    flags=re.IGNORECASE,
)

# Sentence-ish split. Splitting first and testing each fragment keeps this
# LINEAR in document length. An earlier version used a single regex of the
# form `[^.\n]*\b(salary|...)\b[^.\n]*` which is catastrophically
# backtracking-prone - on a 8,000-character posting it ran for minutes and
# was the single slowest thing in the pipeline.
_SPLIT_RE = re.compile(r"[.\n\r;!?]")


def strip_salary_mentions(text, max_chars=6000):
    """
    Removes salary figures, and the sentences carrying them, from posting text.

    This is the difference between an honest 70% and a meaningless 85%. A large
    share of postings state the pay inside the description; feed that to a
    TF-IDF model and it stops predicting salary and starts reading it off the
    page. Run this on every description BEFORE it goes near a vectoriser.
    """
    if pd.isna(text) or text is None:
        return ""
    t = str(text)[:max_chars]
    kept = [seg for seg in _SPLIT_RE.split(t) if not _PAY_WORDS.search(seg)]
    t = " ".join(kept)
    t = _MONEY_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_text(text, max_chars=4000):
    """Lowercase, de-punctuate and truncate posting text for vectorising."""
    if pd.isna(text) or text is None:
        return ""
    t = str(text)[:max_chars].lower()
    t = re.sub(r"[^a-z0-9+#/\.\s-]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


# ── 3. Out-of-fold target encoding (the leak the old code had) ────────────────
#
# THE BUG IN THE PREVIOUS VERSION:
#   maps = build_target_encoding_maps(df_train, ...)
#   df_train = apply_target_encoding(df_train, ...)   <-- here
#
# The comment above it correctly explained why the maps must be fit on the
# training split only, and that part was right. But then those maps were
# applied back to the same training rows they were computed from. So for a
# company with 3 postings, each training row's company feature was partly
# built from that row's own salary.
#
# The model therefore saw a company feature that was unrealistically accurate
# during training, learned to lean on it hard, and then met a test set where
# that feature was merely ordinary. The result is a model that overfits one
# feature and underperforms - which is exactly the shape of a model stuck in
# the mid-50s while its training accuracy looks fine.
#
# The standard fix is out-of-fold encoding: to encode a training row, use maps
# built from the OTHER folds only, so a row never contributes to its own
# feature value. Test rows are encoded from the full training set as normal,
# since they contributed nothing to it either way.

def build_oof_target_encoding(df_train, columns, target_col, smoothing=10,
                              n_folds=5, random_state=42):
    """
    Encodes training rows out-of-fold and returns (encoded_df, full_maps,
    global_mean). The returned maps are fit on all of df_train and are what
    you apply to the test split and ship to the API.
    """
    from sklearn.model_selection import KFold

    # Work on a SLIM frame holding only the columns the encoding needs. The
    # full training frame carries multi-kilobyte `description` strings; doing
    # 5 folds x 8 columns of .loc assignment against that copies the whole
    # thing forty times over and dominates the runtime of the entire script.
    # Encoded values are accumulated in plain numpy arrays and attached once
    # at the end.
    slim = df_train[list(columns) + [target_col]].reset_index(drop=True)
    n = len(slim)
    global_mean = float(slim[target_col].mean())

    encoded = {col: np.full(n, np.nan) for col in columns}

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    for inner_train_idx, inner_val_idx in kf.split(slim):
        fold_maps, fold_global = build_target_encoding_maps(
            slim.iloc[inner_train_idx], columns, target_col, smoothing
        )
        for col in columns:
            vals = slim[col].iloc[inner_val_idx].map(fold_maps[col]).fillna(fold_global)
            encoded[col][inner_val_idx] = vals.to_numpy()

    out = df_train.reset_index(drop=True).copy()
    for col in columns:
        out[col + "_salary_enc"] = encoded[col]

    full_maps, full_global = build_target_encoding_maps(
        slim, columns, target_col, smoothing
    )
    return out, full_maps, full_global


# ── 4. Assembling the numeric/derived block ───────────────────────────────────

def add_engineered_features(df):
    """
    Adds every non-text derived feature to the joined dataset from dataset.py.
    Used by train_model.py; the API mirrors the single-row version of this in
    app/predictor.py.
    """
    out = df.copy()

    # Title-derived signals
    flags = out["title"].apply(title_flags).apply(pd.Series)
    for col in flags.columns:
        out[col] = flags[col]

    out["job_category"] = out["title"].apply(categorize_title)
    out["state"] = out["location"].apply(extract_state) if "location" in out.columns else "Unknown"

    # Structured fields, normalised
    exp_col = "formatted_experience_level" if "formatted_experience_level" in out.columns else "experience_level"
    out["experience_level"] = out.get(exp_col, pd.Series("Unknown", index=out.index)).fillna("Unknown").astype(str)

    wt_col = "formatted_work_type" if "formatted_work_type" in out.columns else "work_type"
    out["work_type"] = out.get(wt_col, pd.Series("Unknown", index=out.index)).fillna("Unknown").astype(str)

    out["company_name"] = out.get("company_name", pd.Series("Unknown", index=out.index)).fillna("Unknown").astype(str)
    out["remote_allowed"] = pd.to_numeric(out.get("remote_allowed"), errors="coerce").fillna(0).astype(int)
    out["sponsored"] = pd.to_numeric(out.get("sponsored"), errors="coerce").fillna(0).astype(int)

    # Company scale. Log-transformed because the distribution spans six orders
    # of magnitude (2 employees to 2,000,000) and the difference between 2 and
    # 200 matters far more than between 200,000 and 200,200.
    for col in ["employee_count", "follower_count"]:
        vals = pd.to_numeric(out.get(col), errors="coerce")
        out[f"log_{col}"] = np.log1p(vals.fillna(0))
        out[f"{col}_missing"] = vals.isna().astype(int)

    out["company_size"] = pd.to_numeric(out.get("company_size"), errors="coerce").fillna(-1)

    # Engagement. `applies` is missing far more often than `views`, and the
    # missingness itself is informative, so we flag it rather than silently
    # imputing.
    views = pd.to_numeric(out.get("views"), errors="coerce")
    applies = pd.to_numeric(out.get("applies"), errors="coerce")
    out["log_views"] = np.log1p(views.fillna(0))
    out["log_applies"] = np.log1p(applies.fillna(0))
    out["applies_missing"] = applies.isna().astype(int)
    out["apply_rate"] = (applies.fillna(0) / views.fillna(0).clip(lower=1)).clip(0, 5)

    # Description shape. Length alone is a surprisingly decent proxy for role
    # seniority: executive and specialist postings run long, hourly retail
    # postings run short.
    if "description" in out.columns:
        desc = out["description"].fillna("").astype(str)
        out["desc_len"] = desc.str.len()
        out["desc_words"] = desc.str.split().str.len().fillna(0)
        out["desc_has_degree"] = desc.str.contains(
            r"bachelor|master|phd|b\.s\.|m\.s\.|degree", case=False, regex=True
        ).astype(int)
        out["desc_years_exp"] = (
            desc.str.extract(r"(\d{1,2})\+?\s*years?\s+(?:of\s+)?experience", flags=re.IGNORECASE)[0]
            .astype(float).fillna(-1).clip(-1, 30)
        )
    else:
        for col in ["desc_len", "desc_words", "desc_has_degree", "desc_years_exp"]:
            out[col] = 0

    return out
