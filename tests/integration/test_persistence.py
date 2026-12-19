"""
Verify that application data survives production
PHP container recreation.

This test must run against the isolated synthetic
production CI environment.
"""

import subprocess

from uuid import uuid4

from test_e2e import (
    api_request,
    wait_for_services,
    BASE_URL,
)


COMPOSE = [
    "docker",
    "compose",
    "--env-file",
    ".env.example",
    "-p",
    "xrag-production-ci",
    "-f",
    "compose.production.yaml",
    "-f",
    "compose.production-ci.yaml",
]


def run_compose(*args):

    return subprocess.run(
        COMPOSE + list(args),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main():

    print("=" * 70)

    print("STIGMERGIC-XRAG DATABASE PERSISTENCE TEST")

    print("=" * 70)

    if BASE_URL != "http://127.0.0.1:13000":

        raise RuntimeError(
            "Persistence testing requires the isolated "
            "production CI environment."
        )

    wait_for_services()

    # Confirm that no external Gemini key is configured.

    status, health = api_request("prediction-health")

    assert status == 200
    assert not health["gemini_key_configured"]


    # --------------------------------------------------------
    # Register a disposable test user
    # --------------------------------------------------------

    email = f"persistence-{uuid4().hex}@example.com"

    password = f"Integration-{uuid4().hex}"

    status, response = api_request(
        "auth/register",
        method="POST",
        payload={
            "name": "Persistence Test User",
            "email": email,
            "password": password,
        },
    )

    assert status == 201, response

    print("PASS: User registered")


    # --------------------------------------------------------
    # Login
    # --------------------------------------------------------

    status, response = api_request(
        "auth/login",
        method="POST",
        payload={
            "email": email,
            "password": password,
        },
    )

    assert status == 200, response

    token = response["token"]

    print("PASS: User authenticated")


    # --------------------------------------------------------
    # Create a prediction record
    # --------------------------------------------------------

    status, prediction = api_request(
        "predict",
        method="POST",
        token=token,
        payload={
            "startup_name": "Persistence Test Startup",
            "total_funding": 1500000,
            "funding_rounds": 2,
            "company_age": 3,
            "milestones": 4,
            "relationships": 8,
            "distinct_people": 6,
            "funding_amount_coverage": 1.0,
            "prediction_date": "2010-06-15",
            "use_llm": False,
        },
    )

    assert status in (200, 201), prediction

    assert prediction["api_requests"] == 0

    record_id = prediction["record_id"]

    print("PASS: Prediction record created")

    print("Prediction record ID:", record_id)


    # --------------------------------------------------------
    # Record the original PHP container ID
    # --------------------------------------------------------

    before = run_compose("ps", "-q", "php")

    assert before

    print("\nOriginal PHP container:", before[:12])


    # --------------------------------------------------------
    # Destroy and recreate the PHP container
    # --------------------------------------------------------

    run_compose(
        "up",
        "-d",
        "--no-build",
        "--no-deps",
        "--force-recreate",
        "--wait",
        "--wait-timeout",
        "120",
        "php",
    )

    after = run_compose("ps", "-q", "php")

    assert after

    assert before != after

    print("New PHP container:", after[:12])

    print("PASS: PHP container successfully recreated")

    wait_for_services()


    # --------------------------------------------------------
    # Login using the same user account
    # --------------------------------------------------------

    status, response = api_request(
        "auth/login",
        method="POST",
        payload={
            "email": email,
            "password": password,
        },
    )

    assert status == 200, response

    new_token = response["token"]

    print("PASS: Registered account survived recreation")


    # --------------------------------------------------------
    # Retrieve the previous prediction
    # --------------------------------------------------------

    status, history = api_request(
        "predictions",
        token=new_token,
    )

    assert status == 200

    record_ids = {
        str(record["id"])
        for record in history["predictions"]
    }

    assert str(record_id) in record_ids

    print("PASS: Prediction history survived recreation")


    # --------------------------------------------------------
    # Validate the saved prediction details
    # --------------------------------------------------------

    status, details = api_request(
        f"predictions/{record_id}",
        token=new_token,
    )

    assert status == 200

    assert details["startup_name"] == (
        "Persistence Test Startup"
    )

    assert details["result"]["prediction"] == (
        prediction["prediction"]
    )

    print("PASS: Saved prediction details preserved")

    print("\n" + "=" * 70)

    print("PASS: PRODUCTION DATABASE PERSISTENCE VERIFIED")

    print("External API calls: 0")

    print("=" * 70)


if __name__ == "__main__":

    main()