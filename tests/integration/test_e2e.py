"""
End-to-end integration tests.

Tests the complete application communication path:

Next.js -> PHP -> Python Flask -> Research engine

Uses synthetic research artifacts and a disposable database.
"""

import json
import os
import time
import unittest

from uuid import uuid4

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


BASE_URL = os.getenv(
    "XRAG_E2E_URL",
    "http://127.0.0.1:13000",
).rstrip("/")


def api_request(
    path,
    method="GET",
    payload=None,
    token=None,
):

    headers = {
        "Accept": "application/json"
    }

    data = None

    if payload is not None:

        headers["Content-Type"] = "application/json"

        data = json.dumps(payload).encode("utf-8")

    if token:

        headers["Authorization"] = f"Bearer {token}"

    request = Request(
        BASE_URL + "/api/" + path.lstrip("/"),
        data=data,
        headers=headers,
        method=method,
    )

    try:

        with urlopen(request, timeout=60) as response:

            status = response.status

            body = response.read().decode("utf-8")

    except HTTPError as exc:

        status = exc.code

        body = exc.read().decode("utf-8")

    return status, json.loads(body) if body else {}


def wait_for_services():

    deadline = time.monotonic() + 300

    print("\nWaiting for application services...")

    while time.monotonic() < deadline:

        try:

            php_status, php = api_request("health")

            research_status, research = api_request(
                "prediction-health"
            )

            if (
                php_status == 200
                and php.get("status") == "ready"
                and research_status == 200
                and research.get("status") == "ready"
            ):

                print("PASS: All application services ready")

                return

        except (
            URLError,
            OSError,
            ValueError,
        ):

            pass

        time.sleep(5)

    raise RuntimeError(
        "Application services did not become ready."
    )


class EndToEndTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        wait_for_services()

        cls.email = f"ci-{uuid4().hex}@example.com"

        cls.password = f"Integration-{uuid4().hex}"

        cls.token = None
        cls.record_id = None

        cls.startup = {
            "total_funding": 1500000,
            "funding_rounds": 2,
            "company_age": 3,
            "milestones": 4,
            "relationships": 8,
            "distinct_people": 6,
            "funding_amount_coverage": 1.0,
            "prediction_date": "2010-06-15",
        }


    def test_01_php_health(self):

        status, data = api_request("health")

        self.assertEqual(status, 200)

        self.assertEqual(data["status"], "ready")

        self.assertEqual(data["database"], "connected")


    def test_02_research_health(self):

        status, data = api_request(
            "prediction-health"
        )

        self.assertEqual(status, 200)

        self.assertEqual(data["status"], "ready")

        self.assertFalse(
            data["gemini_key_configured"]
        )

        artifacts = data["artifacts"]

        self.assertEqual(
            artifacts["historical_companies"],
            630,
        )

        self.assertEqual(
            artifacts["feature_dimensions"],
            [630, 8],
        )

        self.assertTrue(
            artifacts["checksums_verified"]
        )

        self.assertTrue(
            artifacts["matrix_alignment_verified"]
        )


    def test_03_unauthorized_access(self):

        status, _ = api_request("predictions")

        self.assertEqual(status, 401)


    def test_04_registration(self):

        status, data = api_request(
            "auth/register",
            method="POST",
            payload={
                "name": "CI Integration User",
                "email": self.email,
                "password": self.password,
            },
        )

        self.assertEqual(status, 201, data)


    def test_05_login(self):

        status, data = api_request(
            "auth/login",
            method="POST",
            payload={
                "email": self.email,
                "password": self.password,
            },
        )

        self.assertEqual(status, 200, data)

        self.assertTrue(data["token"])

        type(self).token = data["token"]


    def test_06_authenticated_user(self):

        status, data = api_request(
            "auth/me",
            token=self.token,
        )

        self.assertEqual(status, 200, data)


    def test_07_available_models(self):

        status, data = api_request(
            "models",
            token=self.token,
        )

        self.assertEqual(status, 200)

        model_ids = {
            model["id"]
            for model in data["methods"]
        }

        self.assertIn(
            "local_weighted_lr",
            model_ids,
        )

        self.assertIn(
            "revised_aco_llm",
            model_ids,
        )


    def test_08_feature_preview(self):

        status, data = api_request(
            "validate-input",
            method="POST",
            payload=self.startup,
            token=self.token,
        )

        self.assertEqual(status, 200, data)

        self.assertTrue(data["valid"])

        features = data["features"]

        self.assertAlmostEqual(
            features["funding_velocity"],
            500000,
        )

        self.assertAlmostEqual(
            features["milestone_velocity"],
            4 / 3,
        )

        self.assertAlmostEqual(
            features["relationship_density"],
            2,
        )

        self.assertEqual(
            features["evidence_quality"],
            1.0,
        )


    def test_09_invalid_input(self):

        payload = {
            **self.startup,
            "funding_rounds": -2,
        }

        status, data = api_request(
            "validate-input",
            method="POST",
            payload=payload,
            token=self.token,
        )

        self.assertEqual(status, 400)

        self.assertIn("error", data)


    def test_10_generate_prediction(self):

        payload = {
            **self.startup,
            "startup_name": "CI Synthetic Startup",
            "use_llm": False,
        }

        status, data = api_request(
            "predict",
            method="POST",
            payload=payload,
            token=self.token,
        )

        self.assertIn(status, [200, 201], data)

        self.assertIn(
            data["prediction"],
            ["SUCCESS", "FAILURE"],
        )

        self.assertEqual(
            data["prediction_source"],
            "local_weighted_lr",
        )

        self.assertEqual(
            data["api_requests"],
            0,
        )

        self.assertEqual(
            data["retrieval"]["retrieved_candidates"],
            50,
        )

        self.assertEqual(
            len(data["evidence"]),
            10,
        )

        self.assertEqual(
            len(data["convergence"]),
            50,
        )

        self.assertEqual(
            data["optimization"]["solutions_evaluated"],
            1500,
        )

        evidence_ids = {
            peer["evidence_id"]
            for peer in data["evidence"]
        }

        self.assertEqual(len(evidence_ids), 10)

        self.assertIsNotNone(data["record_id"])

        type(self).record_id = data["record_id"]


    def test_11_prediction_history(self):

        status, data = api_request(
            "predictions",
            token=self.token,
        )

        self.assertEqual(status, 200)

        self.assertGreaterEqual(
            data["count"],
            1,
        )

        record_ids = {
            str(record["id"])
            for record in data["predictions"]
        }

        self.assertIn(
            str(self.record_id),
            record_ids,
        )


    def test_12_prediction_details(self):

        status, data = api_request(
            f"predictions/{self.record_id}",
            token=self.token,
        )

        self.assertEqual(status, 200, data)

        self.assertEqual(
            data["startup_name"],
            "CI Synthetic Startup",
        )

        self.assertIn("result", data)


    def test_13_user_data_isolation(self):

        other_email = f"ci-{uuid4().hex}@example.com"

        status, data = api_request(
            "auth/register",
            method="POST",
            payload={
                "name": "Second CI User",
                "email": other_email,
                "password": self.password,
            },
        )

        self.assertEqual(status, 201, data)

        status, data = api_request(
            "auth/login",
            method="POST",
            payload={
                "email": other_email,
                "password": self.password,
            },
        )

        self.assertEqual(status, 200, data)

        other_token = data["token"]

        status, history = api_request(
            "predictions",
            token=other_token,
        )

        self.assertEqual(status, 200)

        self.assertEqual(history["count"], 0)

        status, _ = api_request(
            f"predictions/{self.record_id}",
            token=other_token,
        )

        self.assertIn(status, [403, 404])


    def test_14_research_overview(self):

        status, data = api_request(
            "overview",
            token=self.token,
        )

        self.assertEqual(status, 200)

        self.assertEqual(data["companies"], 1)

        self.assertEqual(data["predictions"], 1)

        self.assertAlmostEqual(
            data["pooled_grounding"],
            0.75,
        )


    def test_15_research_tables(self):

        tables = [
            "metrics",
            "llm-metrics",
            "optimization",
            "grounding",
            "statistics",
            "grounding-statistics",
            "citations",
        ]

        for table in tables:

            with self.subTest(table=table):

                status, data = api_request(
                    f"tables/{table}",
                    token=self.token,
                )

                self.assertEqual(status, 200)

                self.assertGreaterEqual(
                    len(data["rows"]),
                    1,
                )


    def test_16_research_reliability(self):

        status, data = api_request(
            "reliability",
            token=self.token,
        )

        self.assertEqual(status, 200)

        self.assertIn("repeat", data)

        self.assertIn("cross", data)


    def test_17_logout(self):

        status, data = api_request(
            "auth/logout",
            method="POST",
            payload={},
            token=self.token,
        )

        self.assertIn(status, [200, 204], data)

        status, _ = api_request(
            "predictions",
            token=self.token,
        )

        self.assertEqual(status, 401)


if __name__ == "__main__":

    unittest.main(verbosity=2)