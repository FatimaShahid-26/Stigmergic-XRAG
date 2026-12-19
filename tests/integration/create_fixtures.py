"""
Generate synthetic inference and research explorer fixtures
for automated integration testing.

These artifacts contain no original research records.
They must never be used for scientific evaluation or
real-world startup prediction.
"""

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[2]

FIXTURE_ROOT = ROOT / "artifacts" / "ci-fixtures"
INFERENCE_DIR = FIXTURE_ROOT / "inference"
RESULTS_DIR = FIXTURE_ROOT / "results"
CACHE_DIR = FIXTURE_ROOT / "prediction_cache"

sys.path.insert(0, str(ROOT / "src"))

from stigmergic_xrag.prediction.artifacts import InferenceArtifacts

from stigmergic_xrag.prediction.features import (
    ORIGINAL_FEATURES,
    StartupInput,
)

from stigmergic_xrag.prediction.engine import PredictionEngine


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def write_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8",
    )


def write_csv(path, rows):

    path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(
        path,
        index=False,
    )


def generate_population():

    rng = np.random.default_rng(42)

    labels = np.array(
        [1] * 474 + [0] * 156,
        dtype=int,
    )

    rng.shuffle(labels)

    rows = []

    for i, label in enumerate(labels):

        age = float(rng.uniform(1, 8))

        rounds = int(rng.integers(1, 6))

        funding = float(
            rng.integers(50_000, 10_000_000)
        )

        milestones = int(rng.integers(0, 8))

        relationships = int(rng.integers(1, 25))

        distinct_people = int(
            rng.integers(1, relationships + 1)
        )

        rows.append({
            "company_id": f"ci:{i + 1:04d}",
            "prediction_date": "2007-01-01",
            "outcome_date": "2009-01-01",
            "outcome_deadline": "2010-01-01",
            "label": int(label),

            "total_funding": funding,
            "funding_rounds": rounds,
            "company_age": age,

            "funding_velocity": funding / age,

            "milestones": milestones,

            "milestone_velocity": milestones / age,

            "relationships": relationships,

            "relationship_density": distinct_people / age,

            "funding_amount_coverage": 1.0,
            "valid_age_indicator": 1,
            "evidence_quality": 1.0,
        })

    path = INFERENCE_DIR / "historical_population.csv"

    write_csv(path, rows)

    return pd.read_csv(path)


def generate_inference_artifacts():

    INFERENCE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    population = generate_population()

    raw_features = population[
        ORIGINAL_FEATURES
    ].to_numpy(dtype=float)

    labels = population["label"].to_numpy()

    # Reproduce the existing P2 preprocessing structure.

    log_features = np.log1p(raw_features)

    imputer = SimpleImputer(
        strategy="median"
    )

    imputed = imputer.fit_transform(
        log_features
    )

    scaler = MinMaxScaler()

    processed = scaler.fit_transform(
        imputed
    )

    classifier = LogisticRegression(
        class_weight="balanced",
        random_state=42,
        max_iter=1000,
    )

    classifier.fit(processed, labels)

    coefficients = classifier.coef_[0]

    importance = np.abs(coefficients)

    if importance.sum() > 0:

        importance = importance / importance.sum()

    else:

        importance = np.full(8, 1 / 8)

    # Blend learned importance with uniform weights.

    weights = (
        0.8 * importance
        + 0.2 * np.full(8, 1 / 8)
    )

    np.save(
        INFERENCE_DIR / "historical_features.npy",
        processed,
    )

    joblib.dump(
        imputer,
        INFERENCE_DIR / "imputer.joblib",
    )

    joblib.dump(
        scaler,
        INFERENCE_DIR / "scaler.joblib",
    )

    joblib.dump(
        classifier,
        INFERENCE_DIR / "weighted_lr.joblib",
    )

    pd.DataFrame({
        "feature": ORIGINAL_FEATURES,
        "coefficient": coefficients,
        "predictive_weight": weights,
    }).to_csv(
        INFERENCE_DIR / "predictive_feature_weights.csv",
        index=False,
    )

    artifact_names = [
        "historical_population.csv",
        "historical_features.npy",
        "imputer.joblib",
        "scaler.joblib",
        "weighted_lr.joblib",
        "predictive_feature_weights.csv",
    ]

    manifest = {
        "artifact_version": "1.0",
        "configuration": "Revised_ACO",

        "synthetic_fixture": True,

        "purpose": "CI integration testing only",

        "historical_companies": 630,
        "successful_companies": 474,
        "failed_companies": 156,

        "evaluation_cutoff": "2010-01-01",

        "dataset_snapshot_boundary": "2013-12-12",

        "minimum_supported_prediction_date": "2010-01-01",

        "prediction_horizon_months": 36,

        "features": list(ORIGINAL_FEATURES),

        "preprocessing": {
            "log_transform": "log1p",
            "imputation": "median",
            "scaling": "minmax",
        },

        "retrieval": {
            "candidate_k": 50,
            "context_k": 10,
            "standard_similarity_weight": 0.75,
            "predictive_similarity_weight": 0.25,
        },

        "fitness_weights": {
            "relevance": 0.4,
            "diversity": 0.2,
            "quality": 0.15,
            "contrastive": 0.25,
        },

        "aco_config": {
            "n_ants": 30,
            "n_iterations": 50,
            "alpha": 4.0,
            "beta": 10.0,
            "evaporation": 0.2,
            "deposit": 1.0,
            "elite_ants": 3,
            "tau_min": 0.05,
            "tau_max": 5.0,
            "context_k": 10,
            "seed": 42,
        },

        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },

        "source_hashes": {},

        "artifact_hashes": {
            name: sha256_file(INFERENCE_DIR / name)
            for name in artifact_names
        },
    }

    write_json(
        INFERENCE_DIR / "manifest.json",
        manifest,
    )

    print("PASS: Synthetic inference artifacts generated")

    return manifest


def generate_research_results():

    # Use the existing Flask explorer's file definitions
    # instead of duplicating production artifact paths.

    sys.path.insert(0, str(ROOT / "backend"))

    from app import FILES, PRED, EVID, REPEAT, CROSS

    method = "CI_SYNTHETIC"

    generic_row = {
        "method": method,
        "macro_f1": 0.5,
        "fixture": "Synthetic test data only",
    }

    for name, relative_path in FILES.items():

        if name == "grounding":

            rows = [{
                "method": method,
                "claims": 4,
                "supported": 3,
                "contradicted": 0,
                "insufficient": 1,
                "not_assessable": 0,
                "responses": 1,
            }]

        elif name == "optimization":

            rows = [{
                "method": method,
                "fitness": 0.5,
            }]

        else:

            rows = [generic_row]

        write_csv(
            RESULTS_DIR / relative_path,
            rows,
        )

    prediction = {
        "query_id": "ci:query001",
        "method": method,
        "model": "Synthetic fixture",
        "prediction": 1,
        "prediction_text": "SUCCESS",
        "actual_label": 1,
        "explanation": "Synthetic integration test response.",
        "cited_evidence": "E01",
        "limitations": "Not an experimental research result.",
    }

    write_csv(
        RESULTS_DIR / PRED,
        [prediction],
    )

    evidence = {
        "query_id": "ci:query001",
        "method": method,

        "target_startup": {
            "name": "Synthetic startup",
        },

        "historical_peers": [{
            "evidence_id": "E01",
            "historical_outcome": "SUCCESS",
        }],
    }

    evidence_path = RESULTS_DIR / EVID

    evidence_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    evidence_path.write_text(
        json.dumps(evidence) + "\n",
        encoding="utf-8",
    )

    for path in [REPEAT, CROSS]:

        write_json(
            RESULTS_DIR / path,
            {
                "execution_complete": True,
                "synthetic_fixture": True,
            },
        )

    print("PASS: Synthetic Research Explorer results generated")


def verify_fixtures():

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifacts = InferenceArtifacts(
        artifact_dir=INFERENCE_DIR
    )

    print("\nArtifact verification:")

    print(json.dumps(
        artifacts.summary(),
        indent=4,
    ))

    assert artifacts.historical_features.shape == (630, 8)

    assert artifacts.summary()["checksums_verified"]

    assert artifacts.summary()["matrix_alignment_verified"]

    # Inject a placeholder LLM object because this test
    # must not initialize or call an external AI service.

    engine = PredictionEngine(
        artifact_dir=INFERENCE_DIR,
        cache_dir=CACHE_DIR,
        prompt_path=ROOT / "configs/system_prompt.txt",
        llm=object(),
    )

    startup = StartupInput(
        total_funding=1500000,
        funding_rounds=2,
        company_age=3,
        milestones=4,
        relationships=8,
        distinct_people=6,
        funding_amount_coverage=1.0,
        prediction_date="2010-06-15",
    )

    result = engine.predict(
        startup,
        use_llm=False,
    )

    assert result["prediction"] in {
        "SUCCESS", "FAILURE"
    }

    assert result["prediction_source"] == "local_weighted_lr"

    assert result["api_requests"] == 0

    assert result["retrieval"]["retrieved_candidates"] == 50

    assert len(result["evidence"]) == 10

    assert len(result["convergence"]) == 50

    assert result["optimization"]["solutions_evaluated"] == 1500

    print("\nSynthetic prediction verification:")

    print("Prediction:", result["prediction"])

    print("Source:", result["prediction_source"])

    print(
        "Retrieved candidates:",
        result["retrieval"]["retrieved_candidates"],
    )

    print("Selected peers:", len(result["evidence"]))

    print("ACO iterations:", len(result["convergence"]))

    print(
        "Solutions evaluated:",
        result["optimization"]["solutions_evaluated"],
    )

    print("API calls:", result["api_requests"])

    print("\nPASS: Actual prediction engine works with synthetic fixtures")


def main():

    print("=" * 70)

    print("STIGMERGIC-XRAG CI INTEGRATION FIXTURES")

    print("=" * 70)

    generate_inference_artifacts()

    generate_research_results()

    verify_fixtures()

    print("\nFixture directory:", FIXTURE_ROOT)

    print("=" * 70)

    print("PASS: CI FIXTURE PREPARATION COMPLETE")

    print("Original research records used: 0")

    print("External API calls: 0")

    print("=" * 70)


if __name__ == "__main__":

    main()