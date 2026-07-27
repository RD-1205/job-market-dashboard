"""
try_model.py

Poke the trained model by hand, without starting the API or touching Postgres.

    python try_model.py                          # run the built-in sanity checks
    python try_model.py "Senior Data Scientist"  # try one title
    python try_model.py "Staff Engineer" --location "Seattle, WA" --company Amazon

The sanity-check mode is the useful one. It runs pairs of postings whose
relative ordering is not in dispute - an intern should not out-earn a VP - and
tells you whether the model agrees. That's a much better test of whether a
model is sane than staring at a single prediction, because any individual
prediction looks plausible whether or not the model is any good.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

BUCKET_ORDER = ["Under $80K", "High ($80-120K)", "Very High (>$120K)"]

# (label, request, expected bucket). Expectations are deliberately obvious -
# if the model misses these, something is wrong with the artifacts or the
# feature plumbing, not with the model's finer judgement.
SANITY_CASES = [
    ("Senior ML engineer at a big tech firm",
     dict(title="Senior Machine Learning Engineer", experience_level="Mid-Senior level",
          location="San Francisco, CA", company_name="Google", remote_allowed=True),
     "Very High (>$120K)"),
    ("VP of Engineering",
     dict(title="VP of Engineering", experience_level="Executive", location="New York, NY"),
     "Very High (>$120K)"),
    ("Staff data scientist",
     dict(title="Staff Data Scientist", location="Seattle, WA", company_name="Amazon"),
     "Very High (>$120K)"),
    ("Cashier, part time",
     dict(title="Cashier", work_type="Part-time", location="Dayton, OH"),
     "Under $80K"),
    ("Warehouse associate",
     dict(title="Warehouse Associate", location="Memphis, TN"),
     "Under $80K"),
    ("Software engineering INTERN",
     dict(title="Software Engineering Intern", experience_level="Internship",
          location="Austin, TX"),
     "Under $80K"),
    ("Junior accountant",
     dict(title="Junior Accountant", location="Omaha, NE"),
     "Under $80K"),
    ("Registered nurse",
     dict(title="Registered Nurse", location="Boston, MA"),
     None),  # genuinely mid-range; no fixed expectation
]

# Pairs where only ONE thing changes. If the model is really using seniority
# rather than just the job family, the left side must not outrank the right.
ORDERING_CASES = [
    ("Software Engineering Intern", "Senior Software Engineer"),
    ("Junior Data Analyst", "Director of Data Science"),
    ("Assistant Manager", "Chief Financial Officer"),
    ("Entry Level Sales Representative", "VP of Sales"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("title", nargs="?", help="Job title to predict.")
    parser.add_argument("--location", default=None)
    parser.add_argument("--company", default=None)
    parser.add_argument("--experience", default=None)
    parser.add_argument("--work-type", default=None)
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--description", default=None,
                        help="Paste the posting text. Biggest single accuracy lever.")
    args = parser.parse_args()

    try:
        from app.predictor import predict_salary_range, model_metadata
    except ModuleNotFoundError as exc:
        sys.exit(
            f"\nMissing dependency: {exc.name}\n"
            "The saved model is a LightGBM stack, so you need:\n"
            "    pip install -r requirements.txt\n"
        )
    except FileNotFoundError as exc:
        sys.exit(f"\n{exc}\n")

    print("=" * 72)
    print("MODEL:", model_metadata.get("model_name", "unknown"))
    print("  test accuracy      ", f"{model_metadata.get('test_accuracy', 0):.2%}")
    print("  cross-validation   ", f"{model_metadata.get('cv_accuracy_mean', 0):.2%}")
    print("  baseline (majority)", f"{model_metadata.get('majority_class_baseline', 0):.2%}")
    print("  unseen companies   ", f"{model_metadata.get('accuracy_unseen_companies', 0):.2%}")
    print("  trained on         ", f"{model_metadata.get('n_rows_trained', 0):,} postings")
    print("=" * 72)

    # ── Single ad-hoc prediction ─────────────────────────────────────────────
    if args.title:
        result = predict_salary_range(
            title=args.title,
            experience_level=args.experience,
            work_type=args.work_type,
            remote_allowed=args.remote,
            location=args.location,
            company_name=args.company,
            description=args.description,
        )
        print(f"\n  {args.title}")
        if args.location:
            print(f"  location: {args.location}   state parsed as: {result['derived_state']}")
        print(f"  job category parsed as: {result['derived_job_category']}")
        print(f"\n  PREDICTION: {result['predicted_salary_range']}\n")
        for bucket in BUCKET_ORDER:
            p = result["probabilities"].get(bucket, 0.0)
            bar = "#" * int(round(p * 40))
            print(f"    {bucket:20s} {p:6.1%} {bar}")
        return

    # ── Sanity checks ────────────────────────────────────────────────────────
    print("\nSANITY CHECKS - obvious cases the model should not get wrong")
    print("-" * 72)
    passed = failed = 0
    for label, request, expected in SANITY_CASES:
        result = predict_salary_range(**request)
        got = result["predicted_salary_range"]
        confidence = result["probabilities"].get(got, 0.0)

        if expected is None:
            mark = " -- "
        elif got == expected:
            mark = "PASS"
            passed += 1
        else:
            mark = "FAIL"
            failed += 1
        print(f"  [{mark}] {label:38s} -> {got:20s} ({confidence:.0%})")

    print("\nORDERING CHECKS - the left role must not outrank the right one")
    print("-" * 72)
    for junior_title, senior_title in ORDERING_CASES:
        j = predict_salary_range(title=junior_title)["predicted_salary_range"]
        s = predict_salary_range(title=senior_title)["predicted_salary_range"]
        ok = BUCKET_ORDER.index(j) <= BUCKET_ORDER.index(s)
        if ok:
            passed += 1
        else:
            failed += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {junior_title:34s} ({j:18s}) <= {senior_title} ({s})")

    print("-" * 72)
    print(f"  {passed} passed, {failed} failed")
    if failed:
        print("\n  Something is off - most likely the artifacts and the code are out of")
        print("  sync. Re-run `python train_model.py` to regenerate them together.")


if __name__ == "__main__":
    main()
