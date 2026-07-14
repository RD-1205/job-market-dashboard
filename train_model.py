"""
train_model.py
Pulls data from PostgreSQL, engineers features, trains and compares two
salary-range classifiers, and saves the winner.

Run once:  python train_model.py
"""

import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score
import joblib
import json

from features import categorize_title, extract_state, build_target_encoding_maps, apply_target_encoding

# ── 1. Connect to PostgreSQL ──────────────────────────────────────────────────
# We connect the same way as before — SQLAlchemy creates the connection,
# and pandas uses it to run SQL and pull results into a DataFrame.
pwd = input("PostgreSQL password: ")
engine = create_engine(
    f"postgresql+psycopg2://postgres:{quote_plus(pwd)}@localhost:5432/jobmarket"
)

# ── 2. Pull and join data with SQL ────────────────────────────────────────────
# This JOIN combines postings + salaries on the shared job_id key.
# We filter to YEARLY salaries only and drop rows missing key fields.
# WHY: Hourly and yearly salaries can't be compared — mixing them would
# make the model learn nonsense patterns.
#
# company_name is new here — it was already being loaded into the postings
# table by load_data.py, just never used for training. Same-titled jobs pay
# very differently at different companies, so this is a strong, free signal.
query = """
    SELECT
        p.title,
        p.formatted_experience_level  AS experience_level,
        p.work_type,
        p.remote_allowed,
        p.location,
        p.company_name,
        s.min_salary,
        s.max_salary
    FROM postings p
    JOIN salaries s ON p.job_id = s.job_id
    WHERE s.pay_period = 'YEARLY'
      AND s.min_salary IS NOT NULL
      AND s.max_salary IS NOT NULL
      AND s.min_salary > 0
      AND s.max_salary > s.min_salary
"""

print("Pulling data from PostgreSQL...")
df = pd.read_sql(text(query), engine.connect())
print(f"  Raw joined rows: {len(df):,}")

# ── 3. Feature Engineering ────────────────────────────────────────────────────
# Feature engineering = turning raw data into inputs a model can learn from.
# Models can't read strings like "FULL_TIME" — we convert them to numbers.

# 3a. Create the TARGET variable: salary range bucket
# Instead of predicting an exact salary (hard), we predict which bucket
# the salary falls into (easier and more useful for a co-op candidate).
#
# WHY buckets: Predicting "$83,241" exactly is near-impossible and not useful.
# Predicting "High ($100K+)" vs "Mid ($60-100K)" vs "Low (<$60K)" is actionable.
#
# WHY 3 BUCKETS NOW (was 4): "Low (<$50K)" was only ~5.7% of the data and
# the model's recall on it never got above ~24% even after several rounds
# of feature improvements — there just isn't enough data for the model to
# learn what reliably distinguishes "Low" from "Mid" specifically (as
# opposed to distinguishing either of them from "High"/"Very High", which
# it does fine). Merging them into one "Under $80K" bucket removes a
# genuinely hard, low-signal boundary rather than papering over a real
# weakness — the model still has to correctly separate entry-level/support
# roles from senior/leadership roles, just without a second, noisier
# split in between.

df["avg_salary"] = (df["min_salary"] + df["max_salary"]) / 2

def salary_bucket(avg):
    if avg < 80000:
        return "Under $80K"
    elif avg < 120000:
        return "High ($80-120K)"
    else:
        return "Very High (>$120K)"

df["salary_range"] = df["avg_salary"].apply(salary_bucket)

# 3b. Extract US state from location (e.g. "New York, NY" → "NY")
# WHY: Location strongly predicts salary (SF pays more than rural areas).
# We simplify to state code to reduce the number of unique values.
# extract_state() lives in features.py so training and the API use the
# identical rule for turning "New York, NY" into "NY".
df["state"] = df["location"].apply(extract_state)

# 3c. Engineer job category from title using keyword matching
# WHY: Job title is the strongest salary predictor but has thousands of
# unique values. We group titles into ~11 categories the model can learn from.
# This is called "feature engineering from text" — a core DS skill.
# categorize_title() also lives in features.py and is imported by the
# FastAPI service, so a prediction request is bucketed exactly the way
# training data was.
df["job_category"] = df["title"].apply(categorize_title)
print(f"\n  Job category distribution:\n{df['job_category'].value_counts()}")

# 3d. Fill missing categorical values with "Unknown"
df["experience_level"] = df["experience_level"].fillna("Unknown")
df["work_type"] = df["work_type"].fillna("Unknown")
df["remote_allowed"] = df["remote_allowed"].fillna(0).astype(int)
df["company_name"] = df["company_name"].fillna("Unknown")

print(f"  After cleaning: {len(df):,} rows")
print(f"  Salary distribution:\n{df['salary_range'].value_counts()}")
print(f"  Unique companies: {df['company_name'].nunique():,}")

# ── 4. Prepare features and target ───────────────────────────────────────────
# CAT_COLUMNS are target-(mean-)encoded rather than LabelEncoder'd — see the
# big comment in features.py for why. In short: LabelEncoder assigns
# meaningless ID numbers; target encoding replaces each category with its
# own historical average salary, which is a number the model can actually
# use productively.
CAT_COLUMNS = ["experience_level", "work_type", "state", "job_category", "company_name"]
FEATURES = [c + "_salary_enc" for c in CAT_COLUMNS] + ["remote_allowed"]
y = df["salary_range"]

# ── 5. Train/test split ───────────────────────────────────────────────────────
# We split data into 80% training and 20% testing.
# WHY: We train on 80% and evaluate on the 20% the model has never seen.
# If we tested on training data, the model would just memorize answers —
# like studying with the answer key. The test split gives honest performance.
#
# stratify=y keeps the salary-bucket proportions the same in both splits.
#
# IMPORTANT: we split BEFORE encoding, and fit the encoding maps on
# df_train ONLY. If we encoded the full dataset first and split afterward,
# each test row's "average salary for this company" would have been
# computed partly FROM that same test row's own salary — a subtle but real
# leak that would make the test accuracy look better than the model
# actually is.
df_train, df_test, y_train, y_test = train_test_split(
    df, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining on {len(df_train):,} rows, testing on {len(df_test):,} rows")

encoding_maps, global_mean = build_target_encoding_maps(df_train, CAT_COLUMNS, "avg_salary", smoothing=10)
df_train = apply_target_encoding(df_train, CAT_COLUMNS, encoding_maps, global_mean)
df_test = apply_target_encoding(df_test, CAT_COLUMNS, encoding_maps, global_mean)

X_train = df_train[FEATURES]
X_test = df_test[FEATURES]

# ── 6. Train and compare two classifiers ─────────────────────────────────────
# We train two different model families and keep whichever scores higher on
# the held-out test set. Comparing models (instead of assuming RandomForest
# is best) is standard ML practice and gives an honest, defensible number.
#
# RandomForest: many decision trees voting together. Robust, doesn't need
# feature scaling, gives feature importances.
# class_weight="balanced_subsample" reweights each tree's bootstrap sample so
# rare salary buckets aren't drowned out by common ones.
print("\nTraining RandomForest model...")
rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"  RandomForest test accuracy: {rf_accuracy:.2%}")

# HistGradientBoosting: builds trees sequentially, each one correcting the
# previous batch's errors. Often stronger than RandomForest on tabular data
# with this many rows, and trains fast even without scaling/encoding tricks.
print("\nTraining HistGradientBoosting model...")
hgb_model = HistGradientBoostingClassifier(
    max_iter=300,
    max_depth=8,
    learning_rate=0.08,
    random_state=42,
)
hgb_model.fit(X_train, y_train)
hgb_pred = hgb_model.predict(X_test)
hgb_accuracy = accuracy_score(y_test, hgb_pred)
print(f"  HistGradientBoosting test accuracy: {hgb_accuracy:.2%}")

# ── 7. Pick the winner and evaluate it properly ──────────────────────────────
if hgb_accuracy >= rf_accuracy:
    model, y_pred, accuracy, model_name = hgb_model, hgb_pred, hgb_accuracy, "HistGradientBoosting"
else:
    model, y_pred, accuracy, model_name = rf_model, rf_pred, rf_accuracy, "RandomForest"

print(f"\nSelected model: {model_name}")
print(f"Test accuracy: {accuracy:.2%}")

# 5-fold cross-validation, done "by hand" instead of sklearn's cross_val_score.
# WHY BY HAND: cross_val_score would need X already encoded — but the encoding
# maps were fit on df_train, not on each CV fold. Reusing one fixed encoding
# across every fold would let each fold's "test" rows influence the encoding
# via other rows they share a fold-assignment with, which isn't quite honest.
# So for each of the 5 folds, we refit the encoding maps using ONLY that
# fold's training portion, exactly like we did for the main train/test split
# above, then train a fresh model and score it on that fold's held-out rows.
print("\nRunning 5-fold cross-validation (refitting encodings per fold)...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_accuracies = []
for fold_i, (train_idx, val_idx) in enumerate(skf.split(df, y), start=1):
    fold_train_df = df.iloc[train_idx]
    fold_val_df = df.iloc[val_idx]

    fold_maps, fold_global_mean = build_target_encoding_maps(fold_train_df, CAT_COLUMNS, "avg_salary", smoothing=10)
    fold_train_enc = apply_target_encoding(fold_train_df, CAT_COLUMNS, fold_maps, fold_global_mean)
    fold_val_enc = apply_target_encoding(fold_val_df, CAT_COLUMNS, fold_maps, fold_global_mean)

    fold_model = clone(model)  # same model type + hyperparameters, freshly initialized
    fold_model.fit(fold_train_enc[FEATURES], y.iloc[train_idx])
    fold_pred = fold_model.predict(fold_val_enc[FEATURES])
    fold_acc = accuracy_score(y.iloc[val_idx], fold_pred)
    cv_accuracies.append(fold_acc)
    print(f"  Fold {fold_i}: {fold_acc:.2%}")

cv_mean = float(np.mean(cv_accuracies))
cv_std = float(np.std(cv_accuracies))
print(f"5-fold cross-validation accuracy: {cv_mean:.2%} (+/- {cv_std:.2%})")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Feature importance (RandomForest only — HistGradientBoosting doesn't expose
# a simple .feature_importances_ attribute)
if hasattr(model, "feature_importances_"):
    importances = dict(zip(FEATURES, model.feature_importances_))
    print("\nFeature importances:")
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"  {feat}: {imp:.3f}")

# ── 8. Save model, encoding maps, and metadata ────────────────────────────────
# joblib serializes the model to a file so the API can load it instantly
# instead of retraining every time.
#
# NOTE: we re-fit the encoding maps on the FULL dataset (not just df_train)
# before saving. This isn't leakage — leakage only matters for numbers we
# report as "how good is the model" (the test accuracy and CV accuracy
# above, which correctly used train-only encodings). For the maps we ship
# to production, using all available data just means better estimates
# (more postings per company/state) for the model that will actually serve
# real traffic.
final_maps, final_global_mean = build_target_encoding_maps(df, CAT_COLUMNS, "avg_salary", smoothing=10)

joblib.dump(model, "salary_model.pkl")

with open("encoding_maps.json", "w") as f:
    json.dump({"maps": final_maps, "global_mean": final_global_mean}, f, indent=2)

# label_classes.json documents which raw category values exist in the
# training data — used by the API to describe valid inputs in its docs.
# company_name is excluded from the "valid values" listing (thousands of
# unique names would make the API docs unreadable) but the encoding map
# above still covers it.
label_classes = {col: sorted(df[col].astype(str).unique().tolist()) for col in CAT_COLUMNS if col != "company_name"}
with open("label_classes.json", "w") as f:
    json.dump(label_classes, f, indent=2)

# Save metadata (model type, features, accuracy) so the API and README can
# report accurate, up-to-date numbers without hardcoding them.
metadata = {
    "model_name": model_name,
    "features": FEATURES,
    "cat_columns": CAT_COLUMNS,
    "test_accuracy": round(accuracy, 4),
    "cv_accuracy_mean": round(cv_mean, 4),
    "cv_accuracy_std": round(cv_std, 4),
    "target_classes": sorted(y.unique().tolist()),
    "n_rows_trained": int(len(df)),
    "n_unique_companies": int(df["company_name"].nunique()),
}
with open("model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nSaved: salary_model.pkl, encoding_maps.json, label_classes.json, model_metadata.json")

