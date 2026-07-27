# Job Market Salary Predictor

Predicts a salary range for a job posting from its title, description, company, location and structured metadata — trained on real LinkedIn postings that had actual salary data attached (about 36K of them after cleaning).

## What's actually in here

Most "job market" projects are a few charts. This one has a real pipeline: raw postings and nine related tables go into Postgres, get joined and turned into features, feed a two-stage model, and the result is served through an actual API.

- **Data pipeline:** PostgreSQL → pandas → scikit-learn / LightGBM
- **Model:** TF-IDF text model stacked into a gradient-boosted classifier, with out-of-fold encoding at every stage that could leak
- **API:** FastAPI (`/predict`, `/health`, `/model-info`)
- **Tests:** 57 pytest tests, including a suite specifically for the leakage paths that would otherwise inflate the accuracy number silently

## Results

Three classes: **Under $80K**, **High ($80–120K)**, **Very High (>$120K)** — bucketed on the midpoint of a posting's published range.

| | |
|---|---|
| **Test accuracy** | **79.75%** |
| 3-fold CV | 79.45% (± 0.71%) |
| Majority-class baseline | 47.81% |
| Previous version | 54.61% |
| Rows trained on | 35,578 |

Because a single headline number hides the question that actually matters here:

| Slice | Accuracy | n |
|---|---|---|
| Companies seen in training | 81.82% | 5,700 |
| **Companies never seen before** | **71.40%** | 1,416 |
| On-site roles | 80.93% | 6,183 |
| Remote roles | 71.92% | 933 |

The unseen-company number is the one worth trusting. `company_name` is target-encoded, and ~7K companies appear only once or twice, so it would be easy to build a model that looks strong by memorising employer averages and falls apart on anything new. It doesn't — it drops about 10 points and still clears 70%.

## How it got from 54.6% to 79.8%

The previous model was fed six numbers: five group-average encodings plus a remote flag. Three things were capping it, and none of them were fixable by tuning the model.

**1. The features were destroying the data. (+~15 pts)**
`categorize_title()` mapped every title into 12 buckets, so *"Software Engineering Intern"*, *"Staff Software Engineer"* and *"VP of Engineering"* were all literally the same input — three jobs spanning a $150K range, indistinguishable to the model. The title is the most predictive column in the dataset and it was being flattened before training started.

Now the raw title and description go through TF-IDF into a linear model, whose class probabilities are fed to the gradient-boosted model alongside an ordinal seniority score read straight off the title. The text stage alone scores **77.77%**; ablating it from the final model costs **4.58 points**.

**2. Most of the dataset was never loaded. (+~6 pts)**
Eight side tables — skills, industries, benefits, company size, follower counts — were sitting in `archive/`, downloaded, committed, and read by nothing. The old `load_data.py` pulled 13 columns from `postings.csv` and dropped `description`, `company_id` and `skills_desc` on the floor. Without `company_id` there was no way to join a posting to its company's size at all.

**3. There was a target-encoding leak.**
The old code fit encoding maps on the training split (correctly) and then applied them back to those same rows (incorrectly), so each row's company feature was partly computed from its own salary. The model learned to trust that feature heavily in training, then met a weaker version of it at test time. Training rows are now encoded **out-of-fold**, so a row never contributes to its own feature value.

**Plus: 88% more training data, for free.** The old query kept only `pay_period = 'YEARLY'` rows that had *both* a min and max salary. Hourly postings aren't incomparable to salaried ones, they're just in different units — annualising them (and accepting rows that published a single midpoint figure) took the training set from 18,942 rows to 35,578.

### The accuracy that *wasn't* claimed

A large share of postings state their own salary inside the description text. Feeding that to a TF-IDF model gets you about 85% — and a model that isn't predicting anything, it's reading the answer off the page with extra steps.

So `strip_salary_mentions()` removes every currency figure **and the whole sentence around it** before the text is vectorised, because "the base salary range for this position is ___" still leaks: it tells the model a range was published at all, which itself correlates with pay tier. Verified at 1 surviving figure per 5,000 descriptions, and covered by tests in `tests/test_leakage.py`.

The 79.75% is what's left after taking that away.

## Architecture

```
title, description, skills_desc
        │
        ├─ strip salary figures ──► TF-IDF ──► LogisticRegression ──┐
        │                                      (out-of-fold probs)  │
        │                                                           ├──► LightGBM ──► bucket
  84 tabular features ─────────────────────────────────────────────┘
  • target-encoded: experience, work type, state, category,
    company, company industry, job industry, company state
  • seniority (0–7), title flags, description shape
  • company size, follower count, engagement
  • 35 skill flags, 12 benefit flags
```

Two stages rather than one because TF-IDF produces a quarter-million sparse columns, which gradient-boosted trees handle badly and linear models handle well. Each model does what it's good at, and the GBM gets three dense, highly informative columns instead of 250,000 sparse ones.

Both stages use out-of-fold predictions. Skipping that on the text stage is the classic stacking mistake: the linear model has effectively memorised its own training rows, so the GBM learns "just trust the text model" and then collapses on real data.

## Using the API

Runs locally at `http://127.0.0.1:8000`.

### POST /predict

Only `title` is required — everything else has a sane default, since real postings are often missing this metadata.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "title": "Senior Machine Learning Engineer",
        "experience_level": "Mid-Senior level",
        "work_type": "Full-time",
        "remote_allowed": true,
        "location": "San Francisco, CA",
        "company_name": "Google"
      }'
```

```json
{
  "predicted_salary_range": "Very High (>$120K)",
  "probabilities": {
    "Under $80K": 0.0,
    "High ($80-120K)": 0.01,
    "Very High (>$120K)": 0.99
  },
  "derived_job_category": "Data Science / ML",
  "derived_state": "CA"
}
```

Passing the posting's `description` is optional but it's the biggest accuracy lever the API has — that's the text stage, worth 4.6 points. Any salary figures in the text are stripped before the model sees them, so pasting a posting that already states its pay won't shortcut the prediction.

Companies, states and industries the model has never seen don't crash it — they fall back to the dataset average.

**One subtlety worth knowing about.** A request has no `job_id`, so there's no way to look up which skills the posting listed or how many people the company employs. The obvious move is to send `0` for those. That's wrong, and quietly so: in training only 1.5% of rows have zero skills attached, and those rows are 66% "Under $80K" against a 48% base rate — a posting with no structured skill data is usually a thin hourly listing. Defaulting to zero doesn't mean "unknown", it means "this is the kind of job that pays badly", and it would drag every API prediction downward. So `serving_defaults.json` stores the training-set median of every feature, and unsupplied fields fall back to that instead.

### GET /health
Returns `{"status": "ok", "model": "<model name>"}`.

### GET /model-info
Returns `model_metadata.json` — architecture, feature list, and every accuracy number above.

Interactive docs at `/docs` once it's running.

## Running this yourself

### 1. Set up the database

You'll need Postgres locally and the [LinkedIn Job Postings dataset](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) unpacked into `archive/`.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python load_data.py
```

This loads `postings.csv` **with** its text columns plus all nine side tables, and indexes the join keys.

### 2. Train

```bash
python train_model.py
```

| Flag | Effect |
|---|---|
| `--source csv` | Read `archive/*.csv` directly, no database needed |
| `--cache PATH` | Pickle the joined dataset and reuse it — skips re-reading a 500MB CSV every run |
| `--sample N` | Train on N rows to smoke-test the pipeline quickly |
| `--no-text` | Skip the text stage (much faster, ~4.6 points worse) |
| `--skip-cv` | Skip cross-validation, which retrains the whole stack five times |

Prints the accuracy, the ablation without text, the robustness breakdown, a classification report, a confusion matrix and feature importances, then saves `salary_model.pkl`, `encoding_maps.json`, `serving_defaults.json`, `label_classes.json` and `model_metadata.json`.

### 3. Serve

```bash
python -m uvicorn app.main:app --reload
```

### 4. Test

```bash
pytest
```

## Tests

57 tests, all running against a small synthetic model built on the fly (`tests/conftest.py`) — no database, under two seconds.

- `test_features.py` — title→category and location→state parsing
- `test_predictor.py` — encoding, fallbacks for unseen categories, probability output
- `test_api.py` — the HTTP layer: valid requests, bad input, unrecognised categories
- `test_leakage.py` — **the ones that matter most.** Salary scrubbing, out-of-fold encoding, and seniority extraction. A bug in any of these doesn't cause a test failure in the normal sense; it causes a *better-looking* accuracy number, which is much harder to catch and much worse to ship. One test specifically guards against a regex regression that made `strip_salary_mentions` backtrack catastrophically and hang for minutes on long postings.

## Known limitations

- **The middle class is the weak one.** F1 by bucket: 0.89 (Under $80K), 0.80 (Very High), 0.62 (High $80–120K). Same pattern as before — boundaries between adjacent buckets are genuinely fuzzier than the extremes, and a posting at $118K vs $122K is not reliably distinguishable from its text.
- **Remote roles are harder** (71.9% vs 80.9%), which makes sense: the location feature carries much less information when the job isn't tied to a location.
- **Only postings that published a salary** are in the training set, and postings that disclose pay are not a random sample of all postings.
- **~7K companies over 36K rows** means most companies appear once or twice, so `company_name` mostly helps for large, well-known employers. The unseen-company evaluation above quantifies exactly what that's worth.

## Stack

Python, pandas, scikit-learn, LightGBM, FastAPI, Pydantic, pytest, PostgreSQL, SQLAlchemy

## Structure

```
.
├── app/
│   ├── main.py              # FastAPI routes
│   └── predictor.py         # Loads both model stages, reproduces features at request time
├── tests/
│   ├── conftest.py          # Synthetic fixture model
│   ├── test_features.py
│   ├── test_predictor.py
│   ├── test_api.py
│   └── test_leakage.py      # Salary scrubbing, out-of-fold encoding, seniority
├── dataset.py               # Joins postings to all nine side tables, builds the target
├── features.py              # Shared feature engineering (training AND serving)
├── load_data.py             # CSV → PostgreSQL loader
├── train_model.py           # Two-stage training, evaluation, artifact saving
├── requirements.txt
└── pytest.ini
```
