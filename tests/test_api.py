"""
tests/test_api.py

Tests the FastAPI HTTP layer using FastAPI's TestClient (built on httpx),
which sends real HTTP-shaped requests to the app in-process — no server
needs to actually be running for these tests.

Uses the `fixture_model` fixture from conftest.py so these tests exercise
our routing/validation/error-handling code, not the accuracy of the real
trained model.
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


class TestHealthAndInfo:
    def test_health_returns_ok(self, fixture_model):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_model_info_reflects_patched_metadata(self, fixture_model):
        response = client.get("/model-info")
        assert response.status_code == 200
        assert response.json()["model_name"] == "RandomForest (test fixture)"


class TestPredictEndpoint:
    def test_valid_request_returns_200_and_expected_shape(self, fixture_model):
        response = client.post(
            "/predict",
            json={
                "title": "Senior Data Scientist",
                "experience_level": "Mid-Senior level",
                "work_type": "FULL_TIME",
                "remote_allowed": True,
                "location": "New York, NY",
                "company_name": "Big Tech Co",
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert "predicted_salary_range" in body
        assert "probabilities" in body
        assert body["derived_job_category"] == "Data Science / ML"
        assert body["derived_state"] == "NY"

    def test_unrecognized_company_name_does_not_crash(self, fixture_model):
        # The whole point of target encoding is that new/unseen companies
        # gracefully fall back to the dataset average instead of erroring.
        response = client.post(
            "/predict",
            json={"title": "Engineer", "company_name": "Some Company We've Never Seen"},
        )
        assert response.status_code == 200

    def test_only_title_is_required(self, fixture_model):
        # Every other field should default sensibly (Unknown / False) —
        # real job postings are often missing this metadata.
        response = client.post("/predict", json={"title": "Software Engineer"})
        assert response.status_code == 200

    def test_missing_title_returns_422(self, fixture_model):
        response = client.post("/predict", json={"experience_level": "Entry level"})
        assert response.status_code == 422

    def test_blank_title_returns_422(self, fixture_model):
        response = client.post("/predict", json={"title": "   "})
        assert response.status_code == 422

    def test_wrong_type_returns_422(self, fixture_model):
        # remote_allowed should be a bool. Note: Pydantic v2 is lenient and
        # accepts common truthy strings like "yes"/"true"/"1" and coerces
        # them to True — that's expected, not a bug. A nested object,
        # however, can never be coerced to bool and should be rejected.
        response = client.post(
            "/predict", json={"title": "Engineer", "remote_allowed": {"nested": "object"}}
        )
        assert response.status_code == 422

    def test_unknown_experience_level_does_not_crash(self, fixture_model):
        # A value the model never saw during training must fall back to
        # the global mean (see predictor._encode_category), not bubble up
        # as a 500 error.
        response = client.post(
            "/predict",
            json={"title": "Engineer", "experience_level": "Intergalactic Overlord"},
        )
        assert response.status_code == 200

    def test_unknown_location_does_not_crash(self, fixture_model):
        response = client.post(
            "/predict", json={"title": "Engineer", "location": "Nowhereville, ZZ"}
        )
        assert response.status_code == 200
