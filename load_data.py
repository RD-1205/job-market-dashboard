"""
load_data.py

Loads the full LinkedIn Job Postings dataset (CSVs under archive/) into PostgreSQL.

WHAT CHANGED AND WHY:
The original version loaded ONE table (postings) with 13 hand-picked columns.
That quietly threw away almost everything the dataset had to offer:

  - `description`  - the full posting text, by far the richest salary signal
                     available and completely unused until now
  - `company_id`   - without it there is no way to join postings to company
                     size, follower count, or company industry
  - `skills_desc`  - free-text skill requirements
  - the salary columns that live on postings.csv itself
  - and every one of the eight side tables sitting in archive/ (skills,
    industries, benefits, employee counts, ...) which were downloaded,
    committed, and then never read by anything

The model was stuck at ~55% accuracy while being fed 6 numbers derived from
5 columns. Most of the headroom was sitting unloaded on disk. This version
loads everything, so train_model.py can actually reach for it.

Run once:  python load_data.py
"""

from urllib.parse import quote_plus
import os
import sys

import pandas as pd
from sqlalchemy import create_engine, text

# ── Config ────────────────────────────────────────────────────────────────────
DB_USER = "postgres"
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "jobmarket"

ARCHIVE = "archive"
CHUNK_SIZE = 10_000  # load postings in chunks so we don't run out of memory

# Columns we want off postings.csv. The dataset has ~31 columns; these are the
# ones with any plausible relationship to pay. Anything not present in the CSV
# is skipped silently, so this stays working if Kaggle reshuffles the schema.
POSTING_COLUMNS = [
    # identity / join keys
    "job_id", "company_id", "company_name",
    # the text fields - the whole point of this rewrite
    "title", "description", "skills_desc",
    # structured attributes
    "location", "formatted_experience_level", "formatted_work_type", "work_type",
    "remote_allowed", "application_type", "sponsored", "zip_code", "fips",
    # engagement signals - a posting nobody applies to prices differently
    "views", "applies",
    # timing
    "original_listed_time", "listed_time", "expiry", "closed_time",
    # salary columns that live on postings.csv itself (salaries.csv is the
    # authoritative source, but these fill gaps for postings missing there)
    "max_salary", "med_salary", "min_salary", "pay_period", "currency",
    "compensation_type", "normalized_salary",
]

# Side tables: (table_name, csv_path). All small enough to load in one shot.
SIDE_TABLES = [
    ("salaries",           f"{ARCHIVE}/jobs/salaries.csv"),
    ("job_skills",         f"{ARCHIVE}/jobs/job_skills.csv"),
    ("job_industries",     f"{ARCHIVE}/jobs/job_industries.csv"),
    ("benefits",           f"{ARCHIVE}/jobs/benefits.csv"),
    ("companies",          f"{ARCHIVE}/companies/companies.csv"),
    ("employee_counts",    f"{ARCHIVE}/companies/employee_counts.csv"),
    ("company_industries", f"{ARCHIVE}/companies/company_industries.csv"),
    ("industries",         f"{ARCHIVE}/mappings/industries.csv"),
    ("skills",             f"{ARCHIVE}/mappings/skills.csv"),
]


def get_engine():
    pwd = os.environ.get("PGPASSWORD") or input("Enter your PostgreSQL password: ")
    return create_engine(
        f"postgresql+psycopg2://{DB_USER}:{quote_plus(pwd)}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )


def load_postings(engine):
    """Stream postings.csv into the `postings` table, keeping the text columns."""
    csv_path = f"{ARCHIVE}/postings.csv"
    if not os.path.exists(csv_path):
        sys.exit(
            f"\nMissing {csv_path}.\n"
            "Download the LinkedIn Job Postings dataset from Kaggle:\n"
            "  https://www.kaggle.com/datasets/arshkon/linkedin-job-postings\n"
            "and place postings.csv at that path.\n"
        )

    print(f"Loading {csv_path} into PostgreSQL...")
    first_chunk = True
    total_rows = 0

    for chunk in pd.read_csv(csv_path, chunksize=CHUNK_SIZE, low_memory=False):
        available = [c for c in POSTING_COLUMNS if c in chunk.columns]
        chunk = chunk[available]
        chunk.columns = chunk.columns.str.lower().str.replace(" ", "_")

        if "job_id" in chunk.columns:
            chunk = chunk.drop_duplicates(subset=["job_id"])

        # Descriptions can be tens of thousands of characters. Truncating to 8K
        # keeps the table a sane size and costs nothing: the salary-relevant
        # parts of a posting (title recap, seniority, requirements, benefits)
        # are near the top, and the tail is boilerplate EEO language that is
        # identical across thousands of postings.
        if "description" in chunk.columns:
            chunk["description"] = chunk["description"].astype(str).str.slice(0, 8000)

        chunk.to_sql(
            name="postings",
            con=engine,
            if_exists="replace" if first_chunk else "append",
            index=False,
        )

        total_rows += len(chunk)
        first_chunk = False
        print(f"  Loaded {total_rows:,} postings so far...")

    print(f"Done: {total_rows:,} rows in `postings`.")
    return total_rows


def load_side_tables(engine):
    """Load the eight lookup/detail tables that were downloaded but never used."""
    print("\nLoading side tables...")
    for table_name, path in SIDE_TABLES:
        if not os.path.exists(path):
            print(f"  SKIP {table_name} - {path} not found")
            continue

        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.lower().str.replace(" ", "_")

        # companies.csv carries long free-text descriptions we don't need at
        # full length; the useful company signal is size/state/country.
        if table_name == "companies" and "description" in df.columns:
            df["description"] = df["description"].astype(str).str.slice(0, 2000)

        df.to_sql(name=table_name, con=engine, if_exists="replace", index=False)
        print(f"  {table_name}: {len(df):,} rows")


def add_indexes(engine):
    """
    Index the join keys. Without these, the training query's joins across
    nine tables degenerate into repeated sequential scans and take minutes
    instead of seconds.
    """
    print("\nCreating indexes...")
    statements = [
        "CREATE INDEX IF NOT EXISTS idx_postings_job_id ON postings(job_id)",
        "CREATE INDEX IF NOT EXISTS idx_postings_company_id ON postings(company_id)",
        "CREATE INDEX IF NOT EXISTS idx_salaries_job_id ON salaries(job_id)",
        "CREATE INDEX IF NOT EXISTS idx_job_skills_job_id ON job_skills(job_id)",
        "CREATE INDEX IF NOT EXISTS idx_job_industries_job_id ON job_industries(job_id)",
        "CREATE INDEX IF NOT EXISTS idx_benefits_job_id ON benefits(job_id)",
        "CREATE INDEX IF NOT EXISTS idx_employee_counts_cid ON employee_counts(company_id)",
        "CREATE INDEX IF NOT EXISTS idx_company_industries_cid ON company_industries(company_id)",
        "CREATE INDEX IF NOT EXISTS idx_companies_cid ON companies(company_id)",
    ]
    with engine.begin() as conn:
        for stmt in statements:
            try:
                conn.execute(text(stmt))
            except Exception as exc:  # table may be absent if its CSV was missing
                print(f"  skipped: {exc.__class__.__name__}")
    print("  done")


def sanity_check(engine):
    print("\nSanity check:")
    with engine.connect() as conn:
        for table in ["postings"] + [t for t, _ in SIDE_TABLES]:
            try:
                count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
                print(f"  {table:20s} {count:>9,} rows")
            except Exception:
                print(f"  {table:20s}   (missing)")


if __name__ == "__main__":
    engine = get_engine()
    load_postings(engine)
    load_side_tables(engine)
    add_indexes(engine)
    sanity_check(engine)
