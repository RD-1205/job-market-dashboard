"""
dataset.py

Assembles the single wide training table by joining postings to every side
table in the dataset, and builds the salary target.

WHY THIS FILE EXISTS:
The old pipeline had one SQL query living inside train_model.py that touched
two tables. Now that nine tables are involved, plus target construction with
several judgement calls in it, that logic deserves its own module - and it
needs to be runnable from either PostgreSQL (the real pipeline) or straight
off the CSVs (fast local iteration, no database required). Both paths produce
an identical DataFrame, so an experiment run against CSVs is trustworthy.

    from dataset import build_dataset
    df = build_dataset(source="csv")       # reads archive/*.csv
    df = build_dataset(source="postgres")  # reads the jobmarket database
"""

import os
import re

import numpy as np
import pandas as pd

ARCHIVE = "archive"

# ── Salary annualisation ──────────────────────────────────────────────────────
#
# The old query threw away every row that wasn't pay_period = 'YEARLY', which
# discarded roughly half the labelled data - about 20K rows - for no good
# reason. An hourly rate is not incomparable to an annual salary, it's just
# expressed in different units. Converting them onto a common annual basis is
# the standard move and it is what LinkedIn's own `normalized_salary` column
# does internally.
#
# 2080 = 40 hours x 52 weeks, the conventional US full-time year.
PERIOD_MULTIPLIERS = {
    "YEARLY": 1.0,
    "MONTHLY": 12.0,
    "SEMIMONTHLY": 24.0,
    "BIWEEKLY": 26.0,
    "WEEKLY": 52.0,
    "DAILY": 260.0,
    "HOURLY": 2080.0,
}

# Salaries outside this band are almost always data-entry errors: a "$1"
# placeholder, or an hourly rate accidentally filed as YEARLY. Keeping them
# would drag the target encodings around for no reason.
MIN_ANNUAL = 12_000
MAX_ANNUAL = 800_000


# ── Loading ───────────────────────────────────────────────────────────────────

def _read_csv(path, **kwargs):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, low_memory=False, **kwargs)


def _load_from_csv():
    """Read the raw tables from archive/. Returns a dict of DataFrames."""
    postings_path = f"{ARCHIVE}/postings.csv"
    if not os.path.exists(postings_path):
        raise FileNotFoundError(
            f"{postings_path} not found. Download the LinkedIn Job Postings "
            "dataset from Kaggle and place postings.csv there."
        )

    tables = {
        "postings": pd.read_csv(postings_path, low_memory=False),
        "salaries": _read_csv(f"{ARCHIVE}/jobs/salaries.csv"),
        "job_skills": _read_csv(f"{ARCHIVE}/jobs/job_skills.csv"),
        "job_industries": _read_csv(f"{ARCHIVE}/jobs/job_industries.csv"),
        "benefits": _read_csv(f"{ARCHIVE}/jobs/benefits.csv"),
        "companies": _read_csv(f"{ARCHIVE}/companies/companies.csv"),
        "employee_counts": _read_csv(f"{ARCHIVE}/companies/employee_counts.csv"),
        "company_industries": _read_csv(f"{ARCHIVE}/companies/company_industries.csv"),
        "industries": _read_csv(f"{ARCHIVE}/mappings/industries.csv"),
        "skills": _read_csv(f"{ARCHIVE}/mappings/skills.csv"),
    }
    return {k: v for k, v in tables.items() if v is not None}


def _load_from_postgres(password=None):
    """Read the same tables out of the jobmarket database."""
    from urllib.parse import quote_plus
    from sqlalchemy import create_engine

    pwd = password or os.environ.get("PGPASSWORD") or input("PostgreSQL password: ")
    engine = create_engine(
        f"postgresql+psycopg2://postgres:{quote_plus(pwd)}@localhost:5432/jobmarket"
    )

    names = [
        "postings", "salaries", "job_skills", "job_industries", "benefits",
        "companies", "employee_counts", "company_industries", "industries", "skills",
    ]
    tables = {}
    with engine.connect() as conn:
        for name in names:
            try:
                tables[name] = pd.read_sql(f"SELECT * FROM {name}", conn)
            except Exception:
                print(f"  (table `{name}` not available - skipping)")
    return tables


# ── Target construction ───────────────────────────────────────────────────────

def _annualise(frame, min_col, max_col, med_col, period_col):
    """
    Collapse a min/max/med + pay_period row into one annual number.

    The old code required BOTH min and max to be present, which dropped every
    posting that only published a single midpoint figure. We take the midpoint
    when we have a range, and the median when that's all there is.
    """
    lo = pd.to_numeric(frame.get(min_col), errors="coerce")
    hi = pd.to_numeric(frame.get(max_col), errors="coerce")
    med = pd.to_numeric(frame.get(med_col), errors="coerce")

    # Prefer the midpoint of a published range; fall back to the median figure;
    # fall back again to whichever single endpoint exists.
    raw = (lo + hi) / 2
    raw = raw.fillna(med).fillna(lo).fillna(hi)

    mult = frame[period_col].astype(str).str.upper().map(PERIOD_MULTIPLIERS)
    return raw * mult


def build_salary_target(tables):
    """
    Build one authoritative annual salary per job_id.

    salaries.csv is the primary source. Postings that carry their own salary
    columns but have no salaries.csv row are folded in afterwards, which
    recovers a few thousand more labelled examples.
    """
    postings = tables["postings"]
    frames = []

    if "salaries" in tables:
        sal = tables["salaries"].copy()
        sal = sal[sal.get("currency", "USD").astype(str).str.upper().isin(["USD", "NAN"])]
        sal["annual_salary"] = _annualise(sal, "min_salary", "max_salary", "med_salary", "pay_period")
        frames.append(sal[["job_id", "annual_salary"]])

    if {"min_salary", "max_salary", "pay_period"}.issubset(postings.columns):
        p = postings.copy()
        if "currency" in p.columns:
            p = p[p["currency"].astype(str).str.upper().isin(["USD", "NAN"])]
        p["annual_salary"] = _annualise(p, "min_salary", "max_salary", "med_salary", "pay_period")
        frames.append(p[["job_id", "annual_salary"]])

    if not frames:
        raise ValueError("No salary columns found in any table.")

    target = pd.concat(frames, ignore_index=True)
    target = target.dropna(subset=["annual_salary"])
    target = target[target["annual_salary"].between(MIN_ANNUAL, MAX_ANNUAL)]

    # One posting can appear in both sources; average rather than arbitrarily
    # picking one, so neither source silently wins.
    target = target.groupby("job_id", as_index=False)["annual_salary"].mean()
    return target


# ── Joining the side tables ───────────────────────────────────────────────────

def _attach_company_features(df, tables):
    """
    Company size, follower count and industry - all previously unused despite
    sitting in archive/, and all obviously related to pay. A 10,000-person
    public company and a 5-person startup posting the same title are not
    offering the same money, and until now the model had no way to tell them
    apart except by the company's name string.
    """
    if "company_id" not in df.columns:
        df["employee_count"] = np.nan
        df["follower_count"] = np.nan
        df["company_size"] = np.nan
        df["company_industry"] = "Unknown"
        df["company_state"] = "Unknown"
        return df

    if "employee_counts" in tables:
        ec = tables["employee_counts"]
        # employee_counts has multiple snapshots per company over time; keep
        # the most recent reading for each.
        if "time_recorded" in ec.columns:
            ec = ec.sort_values("time_recorded").groupby("company_id", as_index=False).last()
        else:
            ec = ec.groupby("company_id", as_index=False).last()
        df = df.merge(ec[["company_id", "employee_count", "follower_count"]],
                      on="company_id", how="left")
    else:
        df["employee_count"] = np.nan
        df["follower_count"] = np.nan

    if "companies" in tables:
        comp = tables["companies"].copy()
        keep = ["company_id"]
        rename = {}
        if "company_size" in comp.columns:
            keep.append("company_size")
        if "state" in comp.columns:
            keep.append("state")
            rename["state"] = "company_state"
        if "country" in comp.columns:
            keep.append("country")
            rename["country"] = "company_country"
        comp = comp[keep].drop_duplicates(subset=["company_id"]).rename(columns=rename)
        df = df.merge(comp, on="company_id", how="left")

    if "company_industries" in tables:
        ci = tables["company_industries"].drop_duplicates(subset=["company_id"])
        ci = ci.rename(columns={"industry": "company_industry"})
        df = df.merge(ci[["company_id", "company_industry"]], on="company_id", how="left")

    for col, default in [("company_industry", "Unknown"), ("company_state", "Unknown"),
                         ("company_country", "Unknown")]:
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].fillna(default).astype(str)

    for col in ["employee_count", "follower_count", "company_size"]:
        if col not in df.columns:
            df[col] = np.nan

    return df


def _attach_job_industry(df, tables):
    """The industry of the role itself, which is not always the company's."""
    if "job_industries" not in tables:
        df["job_industry"] = "Unknown"
        return df

    ji = tables["job_industries"].drop_duplicates(subset=["job_id"])
    if "industries" in tables:
        ind = tables["industries"].drop_duplicates(subset=["industry_id"])
        ji = ji.merge(ind, on="industry_id", how="left")
        name_col = "industry_name" if "industry_name" in ji.columns else "industry"
        ji["job_industry"] = ji[name_col].astype(str)
    else:
        ji["job_industry"] = ji["industry_id"].astype(str)

    df = df.merge(ji[["job_id", "job_industry"]], on="job_id", how="left")
    df["job_industry"] = df["job_industry"].fillna("Unknown").astype(str)
    return df


def _attach_skills(df, tables):
    """
    Multi-hot the 36 skill codes attached to each posting, plus a count.

    These are cheap, dense and completely unused before now. "IT + ENG" vs
    "ADM + CUST" separates six-figure roles from sub-$60K roles about as
    cleanly as anything else in the dataset.
    """
    if "job_skills" not in tables:
        df["n_skills"] = 0
        return df, []

    js = tables["job_skills"]
    dummies = pd.crosstab(js["job_id"], js["skill_abr"])
    dummies = (dummies > 0).astype(int)
    dummies.columns = [f"skill_{c}" for c in dummies.columns]
    skill_cols = list(dummies.columns)
    dummies["n_skills"] = dummies[skill_cols].sum(axis=1)
    dummies = dummies.reset_index()

    df = df.merge(dummies, on="job_id", how="left")
    for c in skill_cols + ["n_skills"]:
        df[c] = df[c].fillna(0).astype(int)
    return df, skill_cols


def _attach_benefits(df, tables):
    """
    Which benefits a posting advertises, and how many.

    A posting listing "Stock options / 401(k) / Vision" is describing a
    different tier of job than one listing nothing at all, and the count alone
    turns out to carry real signal.
    """
    if "benefits" not in tables:
        df["n_benefits"] = 0
        return df, []

    ben = tables["benefits"]
    # Keep only the common benefit types; the long tail is noise.
    top = ben["type"].value_counts().head(12).index
    ben = ben[ben["type"].isin(top)]

    dummies = pd.crosstab(ben["job_id"], ben["type"])
    dummies = (dummies > 0).astype(int)
    dummies.columns = [f"benefit_{re.sub(r'[^a-z0-9]+', '_', c.lower()).strip('_')}"
                       for c in dummies.columns]
    benefit_cols = list(dummies.columns)
    dummies["n_benefits"] = dummies[benefit_cols].sum(axis=1)
    dummies = dummies.reset_index()

    df = df.merge(dummies, on="job_id", how="left")
    for c in benefit_cols + ["n_benefits"]:
        df[c] = df[c].fillna(0).astype(int)
    return df, benefit_cols


# ── Public entry point ────────────────────────────────────────────────────────

def build_dataset(source="csv", password=None, verbose=True):
    """
    Returns one row per labelled posting, with every joined feature attached
    and `annual_salary` as the regression/bucketing target.
    """
    tables = _load_from_csv() if source == "csv" else _load_from_postgres(password)
    if verbose:
        print("Tables loaded:")
        for name, tbl in tables.items():
            print(f"  {name:20s} {len(tbl):>9,} rows")

    postings = tables["postings"].copy()
    postings.columns = postings.columns.str.lower()

    target = build_salary_target(tables)
    if verbose:
        print(f"\nPostings with a usable annual salary: {len(target):,}")

    # Columns we carry forward from postings. Salary columns are deliberately
    # dropped here - they built the target, and keeping them would be a
    # textbook leak.
    carry = [c for c in [
        "job_id", "company_id", "company_name", "title", "description", "skills_desc",
        "location", "formatted_experience_level", "formatted_work_type", "work_type",
        "remote_allowed", "application_type", "sponsored", "views", "applies",
        "listed_time", "original_listed_time",
    ] if c in postings.columns]

    df = postings[carry].drop_duplicates(subset=["job_id"])
    df = df.merge(target, on="job_id", how="inner")

    df = _attach_company_features(df, tables)
    df = _attach_job_industry(df, tables)
    df, skill_cols = _attach_skills(df, tables)
    df, benefit_cols = _attach_benefits(df, tables)

    if verbose:
        print(f"Final dataset: {len(df):,} rows x {df.shape[1]} columns")
        print(f"  skill flags:   {len(skill_cols)}")
        print(f"  benefit flags: {len(benefit_cols)}")

    df.attrs["skill_cols"] = skill_cols
    df.attrs["benefit_cols"] = benefit_cols
    return df


if __name__ == "__main__":
    d = build_dataset(source="csv")
    print(d.head())
    print(d["annual_salary"].describe())
