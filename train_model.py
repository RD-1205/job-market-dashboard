"""
train_model.py

Trains the salary-range classifier.

WHERE THIS CAME FROM:
The previous version topped out at 54.6% test accuracy on three classes. It
fed the model six numbers: five group-average encodings plus a remote flag.
Three separate things were capping it, none of which were fixable by tuning:

  1. INFORMATION DESTRUCTION. `categorize_title()` collapsed every job title
     into 12 buckets, so "Software Engineering Intern", "Staff Software
     Engineer" and "VP of Engineering" became the same input. The title is
     the single most predictive column in the dataset and it was being
     flattened before the model ever saw it.

  2. UNUSED DATA. Eight side tables (skills, industries, benefits, company
     size, follower counts) sat in archive/, loaded by nobody. The full
     posting `description` was never even read out of the CSV.

  3. A TARGET-ENCODING LEAK. Training rows were encoded using maps built
     from those same rows, so each row's company feature was partly derived
     from its own salary. The model over-trusted that feature in training
     and got a weaker version of it at test time.

This version fixes all three. The architecture is a two-stage stack:

     text  -> TF-IDF -> linear model -> out-of-fold class probabilities  ─┐
                                                                         ├─> GBM -> bucket
     tabular (skills, company, seniority, industry, ...) ────────────────┘

Stacking rather than one model because TF-IDF produces tens of thousands of
sparse columns, which gradient-boosted trees handle badly, while a linear
model handles them very well. Letting each model type do what it's good at
and combining their outputs beats forcing either one to do both.

Run:  python train_model.py                 # reads PostgreSQL
      python train_model.py --source csv    # reads archive/*.csv directly
"""

import argparse
import gc
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import (
    TfidfVectorizer, HashingVectorizer, TfidfTransformer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from scipy.sparse import hstack

from dataset import build_dataset
from features import (
    add_engineered_features,
    build_oof_target_encoding,
    build_target_encoding_maps,
    apply_target_encoding,
    clean_text,
    strip_salary_mentions,
)

RANDOM_STATE = 42

# Categoricals that get target-encoded. company_industry, job_industry and
# company_state are new; all are high-cardinality, which is exactly the case
# target encoding handles better than one-hot.
CAT_COLUMNS = [
    "experience_level", "work_type", "state", "job_category",
    "company_name", "company_industry", "job_industry", "company_state",
]

# Hand-built numeric features from features.add_engineered_features().
NUMERIC_FEATURES = [
    "remote_allowed", "sponsored",
    "seniority", "title_len", "title_words",
    "is_hourly_role", "is_premium_role", "is_intern",
    "is_part_time_title", "is_remote_title", "has_roman_numeral",
    "log_employee_count", "employee_count_missing",
    "log_follower_count", "follower_count_missing",
    "company_size",
    "log_views", "log_applies", "applies_missing", "apply_rate",
    "desc_len", "desc_words", "desc_has_degree", "desc_years_exp",
    "n_skills", "n_benefits",
]


# ── Target ────────────────────────────────────────────────────────────────────

def salary_bucket(avg):
    if avg < 80_000:
        return "Under $80K"
    if avg < 120_000:
        return "High ($80-120K)"
    return "Very High (>$120K)"


# ── Stage 1: text -> class probabilities ──────────────────────────────────────

TEXT_COLS = ["_txt_title", "_txt_desc", "_txt_skills"]


def prepare_text_columns(df, drop_raw=True):
    """
    Cleans the three text fields ONCE and stores them as columns.

    This used to happen inside build_text_matrix(), which meant every
    cross-validation fold re-ran strip_salary_mentions() and clean_text() over
    the whole corpus - five times the work, and five times the peak memory,
    for byte-identical output. Doing it once up front and then dropping the
    raw `description` column (several KB per row x 35K rows) is what keeps the
    training run inside available memory.
    """
    out = df.copy()
    out["_txt_title"] = out["title"].fillna("").map(clean_text)

    if "description" in out.columns:
        # strip_salary_mentions FIRST - see the long note in features.py.
        # Without this the model reads the salary out of the posting text and
        # the accuracy number becomes meaningless.
        out["_txt_desc"] = (
            out["description"].fillna("").map(strip_salary_mentions)
            .map(lambda t: clean_text(t, max_chars=2500))
        )
    else:
        out["_txt_desc"] = ""

    if "skills_desc" in out.columns:
        out["_txt_skills"] = (
            out["skills_desc"].fillna("").map(strip_salary_mentions)
            .map(lambda t: clean_text(t, max_chars=1200))
        )
    else:
        out["_txt_skills"] = ""

    if drop_raw:
        out = out.drop(columns=[c for c in ["description", "skills_desc"] if c in out.columns])
    return out


def build_text_matrix(df, vectorizers=None, fit=False):
    """
    Turns the pre-cleaned text columns into one sparse matrix.

    Title and description get SEPARATE vectorizers rather than being
    concatenated into one string. The title is ~6 words and every one of them
    matters; the description is ~500 words of mostly boilerplate. Sharing a
    vectorizer would let description term frequencies swamp the title's, so
    the two are vectorised independently and stacked side by side - the linear
    model then learns its own weight for each source.
    """
    title = df["_txt_title"]
    desc = df["_txt_desc"]
    skills = df["_txt_skills"]

    if fit:
        vectorizers = {
            # Titles: word 1-2 grams, low min_df because rare senior titles
            # ("distinguished engineer") are precisely the informative ones.
            "title": TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, max_features=40_000,
                sublinear_tf=True, strip_accents="unicode",
            ),
            # Titles again, at character level. Catches "sr.", "sr", "senior",
            # "snr" as related tokens and shrugs off typos, which word n-grams
            # treat as unrelated.
            "title_char": TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                max_features=30_000, sublinear_tf=True,
            ),
            # Descriptions use HASHING, not a fitted vocabulary. A
            # TfidfVectorizer has to build a dict of every n-gram it sees
            # before it can prune down to max_features - on ~28K postings of
            # several thousand characters each that dict runs to tens of
            # millions of entries and exhausts memory. HashingVectorizer maps
            # n-grams straight to a fixed 2^18 columns with no dict at all, so
            # memory is constant in corpus size. The cost is that you can't
            # recover which word a column came from, which we don't need here.
            "desc": make_pipeline(
                HashingVectorizer(
                    n_features=2 ** 18, ngram_range=(1, 2), alternate_sign=False,
                    norm=None, stop_words="english",
                ),
                TfidfTransformer(sublinear_tf=True),
            ),
            "skills": TfidfVectorizer(
                ngram_range=(1, 2), min_df=3, max_features=15_000,
                sublinear_tf=True, stop_words="english",
            ),
        }
        # Fit each block, DROPPING any that produce no features.
        #
        # skills_desc is empty on the large majority of postings. On the full
        # dataset enough of them have text for min_df=3 to leave a vocabulary,
        # but on a small sample - or a CV fold that happens to contain none -
        # TfidfVectorizer raises "After pruning, no terms remain" and takes the
        # whole training run down. Whether a text field is usable is a property
        # of the data, not a bug, so the pipeline records which blocks survived
        # and uses exactly those from then on. `_order` travels with the
        # vectorizers into the pickle, so serving reassembles the matrix with
        # the same blocks in the same positions.
        sources = [("title", title), ("title_char", title), ("desc", desc), ("skills", skills)]
        order, mats = [], []
        for name, values in sources:
            try:
                mat = vectorizers[name].fit_transform(values)
            except ValueError:
                print(f"    (text block '{name}' has no usable terms - skipping it)")
                continue
            if mat.shape[1] == 0:
                continue
            order.append(name)
            mats.append(mat)

        if not mats:
            raise ValueError("No usable text in any field - rerun with --no-text.")

        vectorizers = {k: v for k, v in vectorizers.items() if k in order}
        vectorizers["_order"] = order
    else:
        order = vectorizers["_order"]
        lookup = {"title": title, "title_char": title, "desc": desc, "skills": skills}
        mats = [vectorizers[name].transform(lookup[name]) for name in order]

    return hstack(mats).tocsr(), vectorizers


def _fit_text_clf(X, y):
    return LogisticRegression(
        C=1.5, max_iter=400, solver="lbfgs", class_weight="balanced"
    ).fit(X, y)


def text_stage(df_train, y_train, df_test, classes, n_folds=5, verbose=True):
    """
    Produces out-of-fold text-model probabilities for the training rows and
    full-fit probabilities for the test rows.

    OUT-OF-FOLD IS NOT OPTIONAL HERE. If we fit the text model on all of
    df_train and then fed its predictions on those same rows into the GBM,
    those predictions would be near-perfect (the linear model has effectively
    memorised them) and the GBM would learn "just trust the text model" - then
    collapse on test data where the text predictions are ordinary. Every
    stacking implementation that skips this step reports a great training
    number and a terrible real one.
    """
    oof = np.zeros((len(df_train), len(classes)))

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df_train, y_train), start=1):
        Xtr, vecs = build_text_matrix(df_train.iloc[tr_idx], fit=True)
        Xva, _ = build_text_matrix(df_train.iloc[va_idx], vectorizers=vecs)

        clf = _fit_text_clf(Xtr, y_train.iloc[tr_idx])
        proba = clf.predict_proba(Xva)
        # Column-align in case a fold is missing a class entirely.
        for j, cls in enumerate(classes):
            if cls in clf.classes_:
                oof[va_idx, j] = proba[:, list(clf.classes_).index(cls)]

        # Release the fold's matrices before building the next fold's. Without
        # this, the previous fold's ~250K-column sparse matrices are still
        # referenced while the next pair is being allocated, which roughly
        # doubles peak memory and is enough to get the process OOM-killed.
        del Xtr, Xva, vecs, clf, proba
        gc.collect()

        if verbose:
            print(f"    text fold {fold}/{n_folds} done")

    # Final text model, fit on all training rows, used for the test split and
    # shipped to the API.
    X_full, vecs_full = build_text_matrix(df_train, fit=True)
    final_clf = _fit_text_clf(X_full, y_train)

    X_test, _ = build_text_matrix(df_test, vectorizers=vecs_full)
    raw = final_clf.predict_proba(X_test)
    test_proba = np.zeros((len(df_test), len(classes)))
    for j, cls in enumerate(classes):
        if cls in final_clf.classes_:
            test_proba[:, j] = raw[:, list(final_clf.classes_).index(cls)]

    if verbose:
        text_only = accuracy_score(y_train, classes[oof.argmax(axis=1)])
        print(f"    text-only OOF accuracy: {text_only:.2%}")

    return oof, test_proba, final_clf, vecs_full


# ── Stage 2: tabular + text probabilities -> final model ──────────────────────

def make_gbm():
    """
    LightGBM if available, otherwise sklearn's HistGradientBoosting.

    LightGBM is preferred for its handling of this mixed dense/derived feature
    set and its built-in class weighting, but the fallback keeps this script
    runnable on a plain `pip install -r requirements.txt`.
    """
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=1200,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=25,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ), "LightGBM"
    except ImportError:
        print("  (lightgbm not installed - falling back to HistGradientBoosting)")
        return HistGradientBoostingClassifier(
            max_iter=600, max_depth=8, learning_rate=0.06,
            l2_regularization=1.0, random_state=RANDOM_STATE,
        ), "HistGradientBoosting"


def assemble_tabular(df, skill_cols, benefit_cols, enc_cols, text_proba, classes):
    """Builds the final dense feature frame handed to the GBM."""
    cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    X = df[cols].copy().reset_index(drop=True)

    for c in enc_cols:
        X[c] = np.asarray(df[c])

    for c in skill_cols + benefit_cols:
        if c in df.columns:
            X[c] = np.asarray(df[c])

    for j, cls in enumerate(classes):
        X[f"textproba_{cls}"] = text_proba[:, j]

    return X.astype(float)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["postgres", "csv"], default="postgres")
    parser.add_argument("--no-text", action="store_true",
                        help="Skip the text stage (much faster, notably worse).")
    parser.add_argument("--skip-cv", action="store_true",
                        help="Skip 5-fold CV (it retrains the whole stack 5x).")
    parser.add_argument("--sample", type=int, default=None,
                        help="Train on a random N-row sample. For smoke-testing "
                             "the pipeline quickly; not for real results.")
    parser.add_argument("--cache", default=None, metavar="PATH",
                        help="Pickle the joined dataset here and reuse it on "
                             "later runs. Building it re-reads a 500MB CSV and "
                             "nine side tables, which is pure waste when you're "
                             "iterating on the model rather than the data.")
    args = parser.parse_args()

    t0 = time.time()

    # ── 1. Build the joined dataset ───────────────────────────────────────────
    print("=" * 70)
    print("STEP 1  Building dataset")
    print("=" * 70)
    if args.cache and os.path.exists(args.cache):
        print(f"  Loading cached dataset from {args.cache}")
        df = pd.read_pickle(args.cache)
    else:
        df = build_dataset(source=args.source)
        if args.cache:
            df.to_pickle(args.cache)
            print(f"  Cached dataset to {args.cache}")

    if args.sample and args.sample < len(df):
        attrs = df.attrs
        df = df.sample(args.sample, random_state=RANDOM_STATE).reset_index(drop=True)
        df.attrs = attrs
        print(f"  SAMPLED down to {len(df):,} rows - results are not comparable "
              f"to a full run.")
    skill_cols = df.attrs.get("skill_cols", [])
    benefit_cols = df.attrs.get("benefit_cols", [])

    # ── 2. Feature engineering ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 2  Feature engineering")
    print("=" * 70)
    df = add_engineered_features(df)
    df["salary_range"] = df["annual_salary"].apply(salary_bucket)

    # Clean the text once here rather than once per fold, and drop the raw
    # description column afterwards to reclaim the memory.
    if not args.no_text:
        df = prepare_text_columns(df)
        gc.collect()

    print(f"  Rows: {len(df):,}")
    print(f"  Salary bucket distribution:\n{df['salary_range'].value_counts()}")
    baseline = float(df["salary_range"].value_counts(normalize=True).max())
    print(f"  Majority-class baseline: {baseline:.2%}")

    y = df["salary_range"]
    classes = np.array(sorted(y.unique()))

    # ── 3. Split ──────────────────────────────────────────────────────────────
    df_train, df_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    df_train = df_train.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    print(f"\n  Train: {len(df_train):,}   Test: {len(df_test):,}")

    # ── 4. Target encoding, out-of-fold on train ──────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 3  Out-of-fold target encoding")
    print("=" * 70)
    cat_cols = [c for c in CAT_COLUMNS if c in df.columns]
    df_train_enc, enc_maps, global_mean = build_oof_target_encoding(
        df_train, cat_cols, "annual_salary", smoothing=20, random_state=RANDOM_STATE
    )
    df_test_enc = apply_target_encoding(df_test, cat_cols, enc_maps, global_mean)
    enc_cols = [c + "_salary_enc" for c in cat_cols]
    print(f"  Encoded out-of-fold: {', '.join(cat_cols)}")

    # ── 5. Text stage ─────────────────────────────────────────────────────────
    if args.no_text:
        oof_proba = np.zeros((len(df_train), len(classes)))
        test_proba = np.zeros((len(df_test), len(classes)))
        text_clf, vectorizers = None, None
    else:
        print("\n" + "=" * 70)
        print("STEP 4  Text stage (TF-IDF -> logistic regression, out-of-fold)")
        print("=" * 70)
        oof_proba, test_proba, text_clf, vectorizers = text_stage(
            df_train, y_train, df_test, classes
        )

    # ── 6. Final model ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 5  Gradient-boosted final model")
    print("=" * 70)
    X_train = assemble_tabular(df_train_enc, skill_cols, benefit_cols, enc_cols, oof_proba, classes)
    X_test = assemble_tabular(df_test_enc, skill_cols, benefit_cols, enc_cols, test_proba, classes)
    print(f"  Feature count: {X_train.shape[1]}")

    model, model_name = make_gbm()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n  {model_name} test accuracy: {accuracy:.2%}")

    # Ablation: the same GBM without the text-stage columns, so the README can
    # state honestly how much the text pipeline is actually worth rather than
    # asserting it.
    ablation_acc = None
    if not args.no_text:
        text_free = [c for c in X_train.columns if not c.startswith("textproba_")]
        ablation = clone(model)
        ablation.fit(X_train[text_free], y_train)
        ablation_acc = accuracy_score(y_test, ablation.predict(X_test[text_free]))
        print(f"  Same model WITHOUT text features: {ablation_acc:.2%}"
              f"  (text is worth +{accuracy - ablation_acc:.2%})")

    # ── Robustness breakdown ─────────────────────────────────────────────────
    # A single headline accuracy hides the question that actually matters for
    # this model: does it work on employers it has never seen, or is it
    # leaning on memorised company averages?
    #
    # company_name is target-encoded, and ~7K of the companies in this dataset
    # appear only once or twice. If the model were mostly recalling "postings
    # at this specific company pay X", accuracy on unseen companies would fall
    # off a cliff. Splitting the test set both ways and printing both numbers
    # makes that visible instead of leaving it to be assumed either way.
    print("\nRobustness breakdown:")
    seen_mask = df_test["company_name"].isin(set(df_train["company_name"])).to_numpy()
    print(f"  overall                    {accuracy:.2%}  (n={len(y_test)})")
    if seen_mask.any() and (~seen_mask).any():
        seen_acc = accuracy_score(y_test[seen_mask], y_pred[seen_mask])
        unseen_acc = accuracy_score(y_test[~seen_mask], y_pred[~seen_mask])
        print(f"  companies seen in training {seen_acc:.2%}  (n={seen_mask.sum()})")
        print(f"  companies NEVER seen       {unseen_acc:.2%}  (n={(~seen_mask).sum()})")
    else:
        unseen_acc = None

    for label, mask in [
        ("remote roles", (df_test["remote_allowed"] == 1).to_numpy()),
        ("on-site roles", (df_test["remote_allowed"] == 0).to_numpy()),
    ]:
        if mask.sum() > 50:
            print(f"  {label:26s} {accuracy_score(y_test[mask], y_pred[mask]):.2%}  (n={mask.sum()})")

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=list(classes)),
        index=[f"actual {c}" for c in classes],
        columns=[f"pred {c}" for c in classes],
    ))

    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=X_train.columns)
        print("\nTop 25 features:")
        print(imp.sort_values(ascending=False).head(25).to_string())

    # ── 7. Cross-validation ───────────────────────────────────────────────────
    # Refits the encodings and the text stage inside each fold, same as the
    # main split, so the CV number is honest rather than sharing information
    # across folds.
    cv_mean = cv_std = None
    if not args.skip_cv:
        print("\n" + "=" * 70)
        print("STEP 6  5-fold cross-validation")
        print("=" * 70)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = []
        for fold, (tr_idx, va_idx) in enumerate(skf.split(df, y), start=1):
            f_train = df.iloc[tr_idx].reset_index(drop=True)
            f_val = df.iloc[va_idx].reset_index(drop=True)
            f_ytrain = y.iloc[tr_idx].reset_index(drop=True)
            f_yval = y.iloc[va_idx].reset_index(drop=True)

            f_train_enc, f_maps, f_gm = build_oof_target_encoding(
                f_train, cat_cols, "annual_salary", smoothing=20, random_state=RANDOM_STATE
            )
            f_val_enc = apply_target_encoding(f_val, cat_cols, f_maps, f_gm)

            if args.no_text:
                f_oof = np.zeros((len(f_train), len(classes)))
                f_vproba = np.zeros((len(f_val), len(classes)))
            else:
                f_oof, f_vproba, _, _ = text_stage(
                    f_train, f_ytrain, f_val, classes, n_folds=3, verbose=False
                )

            f_Xtr = assemble_tabular(f_train_enc, skill_cols, benefit_cols, enc_cols, f_oof, classes)
            f_Xva = assemble_tabular(f_val_enc, skill_cols, benefit_cols, enc_cols, f_vproba, classes)

            f_model = clone(model)
            f_model.fit(f_Xtr, f_ytrain)
            score = accuracy_score(f_yval, f_model.predict(f_Xva))
            cv_scores.append(score)
            print(f"  Fold {fold}: {score:.2%}")

        cv_mean, cv_std = float(np.mean(cv_scores)), float(np.std(cv_scores))
        print(f"  5-fold CV: {cv_mean:.2%} (+/- {cv_std:.2%})")

    # ── 8. Save ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 7  Saving artifacts")
    print("=" * 70)

    # Encoding maps for production are refit on the FULL dataset. Not leakage:
    # every number reported above was computed with train-only encodings. This
    # just gives the shipped model better estimates.
    final_maps, final_gm = build_target_encoding_maps(df, cat_cols, "annual_salary", smoothing=20)

    joblib.dump(
        {
            "model": model,
            "text_clf": text_clf,
            "vectorizers": vectorizers,
            "classes": list(classes),
            "feature_order": list(X_train.columns),
            "numeric_features": [c for c in NUMERIC_FEATURES if c in df.columns],
            "cat_columns": cat_cols,
            "skill_cols": skill_cols,
            "benefit_cols": benefit_cols,
        },
        "salary_model.pkl",
        compress=3,
    )

    with open("encoding_maps.json", "w") as f:
        json.dump({"maps": final_maps, "global_mean": final_gm}, f)

    # ── Serving defaults ─────────────────────────────────────────────────────
    # TRAIN/SERVE SKEW, and why this file exists.
    #
    # A prediction request has a title, maybe a company and a location. It has
    # no job_id, so there is no way to look up which skills the posting listed,
    # which benefits it advertised, how many views it got, or how many people
    # the company employs. The obvious thing is to send 0 for all of those.
    #
    # That is wrong, and quietly so. In training only 1.5% of rows have zero
    # skills attached - and those rows are 66% "Under $80K" against a 48% base
    # rate, because a posting with no structured skill data is usually a thin
    # hourly listing. Defaulting to zero therefore doesn't say "unknown", it
    # says "this is the kind of posting that pays badly", and every API
    # prediction gets dragged downward by a feature the caller never supplied.
    #
    # So we save the training-set median of every feature and use THAT as the
    # fallback. An unsupplied field then places the row at the centre of the
    # data rather than in a rare and misleading corner of it.
    serving_defaults = X_train.median(axis=0).to_dict()
    with open("serving_defaults.json", "w") as f:
        json.dump({k: float(v) for k, v in serving_defaults.items()}, f, indent=2)

    label_classes = {
        col: sorted(df[col].astype(str).unique().tolist())
        for col in cat_cols if col != "company_name" and df[col].nunique() < 300
    }
    with open("label_classes.json", "w") as f:
        json.dump(label_classes, f, indent=2)

    metadata = {
        "model_name": f"{model_name} + TF-IDF text stack",
        "architecture": "TF-IDF(title,desc,skills) -> LogisticRegression -> OOF probs -> GBM(tabular + probs)",
        "numeric_features": [c for c in NUMERIC_FEATURES if c in df.columns],
        "cat_columns": cat_cols,
        "feature_order": list(X_train.columns),
        "n_features": int(X_train.shape[1]),
        "test_accuracy": round(float(accuracy), 4),
        "test_accuracy_without_text": round(float(ablation_acc), 4) if ablation_acc is not None else None,
        "cv_accuracy_mean": round(cv_mean, 4) if cv_mean is not None else None,
        "cv_accuracy_std": round(cv_std, 4) if cv_std is not None else None,
        "majority_class_baseline": round(baseline, 4),
        "target_classes": list(classes),
        "n_rows_trained": int(len(df)),
        "n_unique_companies": int(df["company_name"].nunique()),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open("model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("  salary_model.pkl, encoding_maps.json, label_classes.json, model_metadata.json")
    print(f"\nTotal time: {time.time() - t0:.0f}s")
    prev = "was 54.61% test / 53.92% CV"
    cv_txt = f" / {cv_mean:.2%} CV" if cv_mean is not None else ""
    print(f"\nRESULT: {accuracy:.2%} test{cv_txt}   ({prev})")


if __name__ == "__main__":
    main()
