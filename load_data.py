from urllib.parse import quote_plus
"""
load_data.py

Loads LinkedIn job postings CSV into PostgreSQL.
Run once to set up the database.
"""

import pandas as pd
from sqlalchemy import create_engine, text

# ── Config ────────────────────────────────────────────────────────────────────
DB_USER     = "postgres"
DB_PASSWORD = input("Enter your PostgreSQL password: ")
DB_HOST     = "localhost"
DB_PORT     = "5432"
DB_NAME     = "jobmarket"

CSV_PATH    = "archive/postings.csv"
CHUNK_SIZE  = 10_000  # load in chunks so we don't run out of memory

# ── Connect ───────────────────────────────────────────────────────────────────
engine = create_engine(
    f"postgresql+psycopg2://{DB_USER}:{quote_plus(DB_PASSWORD)}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)
# ── Load CSV in chunks ────────────────────────────────────────────────────────
print(f"Loading {CSV_PATH} into PostgreSQL...")

# Only keep the columns we actually need for analysis
COLUMNS = [
    "job_id", "title", "company_name", "location", "country",
    "listed_time", "expiry_time", "remote_allowed",
    "views", "applies", "job_posting_url",
    "formatted_experience_level", "work_type"
]

first_chunk = True
total_rows  = 0

for chunk in pd.read_csv(CSV_PATH, chunksize=CHUNK_SIZE, low_memory=False):
    # Keep only available columns (some may be missing)
    available = [c for c in COLUMNS if c in chunk.columns]
    chunk = chunk[available]

    # Clean up
    chunk.columns = chunk.columns.str.lower().str.replace(" ", "_")
    chunk = chunk.drop_duplicates(subset=["job_id"] if "job_id" in chunk.columns else None)

    # Write to DB — replace table on first chunk, append after
    chunk.to_sql(
        name="postings",
        con=engine,
        if_exists="replace" if first_chunk else "append",
        index=False
    )

    total_rows  += len(chunk)
    first_chunk  = False
    print(f"  Loaded {total_rows:,} rows so far...")

print(f"\nDone! {total_rows:,} rows loaded into the 'postings' table.")

# ── Quick sanity check ────────────────────────────────────────────────────────
with engine.connect() as conn:
    result = conn.execute(text("SELECT COUNT(*) FROM postings"))
    count  = result.scalar()
    print(f"Database confirms: {count:,} rows in postings table.")
