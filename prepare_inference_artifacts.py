import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

SOURCE_ROOT = (
    PROJECT_ROOT / "../../Stigmergic-XRAG"
).resolve()

REPRODUCTION_ROOT = (
    PROJECT_ROOT / "../../Stigmergic-XRAG_Reproduction"
).resolve()

FEATURE_DIR = (
    SOURCE_ROOT / "data/processed/primary_2013"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts/inference"

REFERENCE_WEIGHTS = (
    REPRODUCTION_ROOT
    / "results/revised_evaluation"
    / "revised_feature_importance.csv"
)

EVALUATION_CUTOFF = pd.Timestamp("2010-01-01")

SEED = 42

ORIGINAL_FEATURES = [
    "total_funding",
    "funding_rounds",
    "company_age",
    "funding_velocity",
    "milestones",
    "milestone_velocity",
    "relationships",
    "relationship_density",
]

DATE_COLUMNS = [
    "prediction_date",
    "outcome_date",
    "outcome_deadline",
]

QUALITY_COLUMNS = [
    "funding_amount_coverage",
    "valid_age_indicator",
]


# ============================================================
# Utility
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


# ============================================================
# Historical population
# ============================================================

def load_historical_population():

    original_path = (
        FEATURE_DIR / "original_features_raw.csv"
    )

    quality_path = (
        FEATURE_DIR / "feature_quality_indicators.csv"
    )

    original = pd.read_csv(original_path)

    quality = pd.read_csv(quality_path)

    for column in DATE_COLUMNS:

        original[column] = pd.to_datetime(
            original[column],
            errors="raise"
        )

    assert len(original) == 1654
    assert original["company_id"].is_unique
    assert quality["company_id"].is_unique

    assert set(original["company_id"]) == set(
        quality["company_id"]
    )

    historical = original[
        original["prediction_date"].lt(
            EVALUATION_CUTOFF
        )
        &
        original["outcome_date"].lt(
            EVALUATION_CUTOFF
        )
    ].copy()

    historical = historical.sort_values(
        ["prediction_date", "company_id"]
    ).reset_index(drop=True)

    assert len(historical) == 630

    assert historical["label"].value_counts().to_dict() == {
        1: 474,
        0: 156
    }

    historical = historical.merge(
        quality[["company_id"] + QUALITY_COLUMNS],
        on="company_id",
        how="left",
        validate="one_to_one",
        sort=False
    )

    assert historical[QUALITY_COLUMNS].notna().all().all()

    quality_values = historical[
        QUALITY_COLUMNS
    ].to_numpy(dtype=float)

    assert np.isfinite(quality_values).all()
    assert ((quality_values >= 0)
            & (quality_values <= 1)).all()

    historical["evidence_quality"] = (
        historical[QUALITY_COLUMNS].mean(axis=1)
    )

    print("\nHistorical population:", len(historical))

    print("\nOutcome distribution:")

    print(historical["label"].value_counts())

    print(
        "\nLatest historical outcome:",
        historical["outcome_date"].max()
    )

    return historical


# ============================================================
# P2 preprocessing
# ============================================================

def fit_preprocessing(historical):

    raw_features = historical[
        ORIGINAL_FEATURES
    ].to_numpy(dtype=float)

    assert raw_features.shape == (630, 8)

    assert not np.isinf(raw_features).any()

    observed = raw_features[
        ~np.isnan(raw_features)
    ]

    assert np.all(observed >= 0)

    assert not np.isnan(
        raw_features
    ).all(axis=0).any()

    # Exact revised research preprocessing.

    imputer = SimpleImputer(
        strategy="median"
    )

    scaler = MinMaxScaler()

    log_features = np.log1p(raw_features)

    imputed_features = imputer.fit_transform(
        log_features
    )

    processed_features = scaler.fit_transform(
        imputed_features
    )

    assert processed_features.shape == (630, 8)

    assert np.isfinite(processed_features).all()

    print("\nPASS: P2 preprocessing fitted.")

    print(
        "Processed feature dimensions:",
        processed_features.shape
    )

    return imputer, scaler, processed_features


# ============================================================
# Predictive feature weights
# ============================================================

def fit_predictive_model(
    historical,
    processed_features
):

    labels = historical[
        "label"
    ].to_numpy(dtype=int)

    model = LogisticRegression(
        class_weight="balanced",
        C=1.0,
        max_iter=2000,
        random_state=SEED
    )

    model.fit(
        processed_features,
        labels
    )

    importance = np.abs(
        model.coef_[0]
    )

    assert importance.sum() > 0

    predictive_weights = (
        0.80 * importance / importance.sum()
        + 0.20 / len(ORIGINAL_FEATURES)
    )

    assert np.isclose(
        predictive_weights.sum(),
        1.0
    )

    weights_df = pd.DataFrame({
        "feature": ORIGINAL_FEATURES,
        "coefficient": model.coef_[0],
        "predictive_weight": predictive_weights
    })

    print("\nPredictive feature weights:")

    print(
        weights_df.sort_values(
            "predictive_weight",
            ascending=False
        ).to_string(index=False)
    )

    return model, weights_df


# ============================================================
# Reconciliation with completed research
# ============================================================

def verify_against_reference(weights_df):

    if not REFERENCE_WEIGHTS.is_file():

        raise FileNotFoundError(
            f"Reference weights missing: "
            f"{REFERENCE_WEIGHTS}"
        )

    reference = pd.read_csv(
        REFERENCE_WEIGHTS
    )

    assert reference["feature"].is_unique

    reference = reference.set_index(
        "feature"
    ).loc[ORIGINAL_FEATURES]

    generated = weights_df.set_index(
        "feature"
    ).loc[ORIGINAL_FEATURES]

    comparison = pd.DataFrame({
        "reference_weight":
            reference["predictive_weight"],

        "generated_weight":
            generated["predictive_weight"]
    })

    comparison["absolute_difference"] = np.abs(
        comparison["reference_weight"]
        - comparison["generated_weight"]
    )

    print("\nReference reconciliation:")

    print(comparison.to_string())

    maximum_difference = float(
        comparison["absolute_difference"].max()
    )

    print(
        "\nMaximum absolute difference:",
        maximum_difference
    )

    np.testing.assert_allclose(
        generated["predictive_weight"],
        reference["predictive_weight"],
        rtol=1e-6,
        atol=1e-8
    )

    print(
        "\nPASS: Predictive weights match "
        "the completed research."
    )

    return maximum_difference


# ============================================================
# Persist inference artifacts
# ============================================================

def save_artifacts(
    historical,
    imputer,
    scaler,
    processed_features,
    model,
    weights_df,
    maximum_difference
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    historical.to_csv(
        OUTPUT_DIR / "historical_population.csv",
        index=False
    )

    np.save(
        OUTPUT_DIR / "historical_features.npy",
        processed_features
    )

    joblib.dump(
        imputer,
        OUTPUT_DIR / "imputer.joblib"
    )

    joblib.dump(
        scaler,
        OUTPUT_DIR / "scaler.joblib"
    )

    joblib.dump(
        model,
        OUTPUT_DIR / "weighted_lr.joblib"
    )

    weights_df.to_csv(
        OUTPUT_DIR / "predictive_feature_weights.csv",
        index=False
    )

    artifact_names = [
        "historical_population.csv",
        "historical_features.npy",
        "imputer.joblib",
        "scaler.joblib",
        "weighted_lr.joblib",
        "predictive_feature_weights.csv",
    ]

    artifact_hashes = {
        name: sha256_file(OUTPUT_DIR / name)
        for name in artifact_names
    }

    manifest = {
        "artifact_version": "1.0",

        "configuration": "Revised_ACO",

        "historical_companies": len(historical),

        "successful_companies": int(
            historical["label"].eq(1).sum()
        ),

        "failed_companies": int(
            historical["label"].eq(0).sum()
        ),

        "evaluation_cutoff": "2010-01-01",

        "dataset_snapshot_boundary": "2013-12-12",

        "minimum_supported_prediction_date": "2010-01-01",

        "prediction_horizon_months": 36,

        "features": ORIGINAL_FEATURES,

        "preprocessing": {
            "log_transform": "log1p",
            "imputation": "median",
            "scaling": "minmax"
        },

        "retrieval": {
            "candidate_k": 50,
            "context_k": 10,
            "standard_similarity_weight": 0.75,
            "predictive_similarity_weight": 0.25
        },

        "fitness_weights": {
            "relevance": 0.40,
            "diversity": 0.20,
            "quality": 0.15,
            "contrastive": 0.25
        },

        "aco_config": {
            "n_ants": 30,
            "n_iterations": 50,
            "alpha": 4.0,
            "beta": 10.0,
            "evaporation": 0.20,
            "deposit": 1.0,
            "elite_ants": 3,
            "tau_min": 0.05,
            "tau_max": 5.0,
            "context_k": 10,
            "seed": SEED
        },

        "reference_weight_max_difference":
            maximum_difference,

        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__
        },

        "source_hashes": {
            "original_features_raw.csv": sha256_file(
                FEATURE_DIR / "original_features_raw.csv"
            ),
            "feature_quality_indicators.csv": sha256_file(
                FEATURE_DIR / "feature_quality_indicators.csv"
            ),
            "revised_feature_importance.csv": sha256_file(
                REFERENCE_WEIGHTS
            )
        },

        "artifact_hashes": artifact_hashes
    }

    with open(
        OUTPUT_DIR / "manifest.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nGenerated inference artifacts:")

    for path in sorted(OUTPUT_DIR.iterdir()):

        print(
            f"  {path.name:<40}"
            f"{path.stat().st_size:>10,} bytes"
        )


# ============================================================
# Main execution
# ============================================================

def main():

    print("=" * 65)

    print("STIGMERGIC-XRAG INFERENCE ARTIFACT PREPARATION")

    print("=" * 65)

    print("\nSource directory:", SOURCE_ROOT)

    print("Output directory:", OUTPUT_DIR)

    historical = load_historical_population()

    imputer, scaler, processed = fit_preprocessing(
        historical
    )

    model, weights_df = fit_predictive_model(
        historical,
        processed
    )

    maximum_difference = verify_against_reference(
        weights_df
    )

    save_artifacts(
        historical,
        imputer,
        scaler,
        processed,
        model,
        weights_df,
        maximum_difference
    )

    print("\n" + "=" * 65)

    print("PASS: INFERENCE ARTIFACT PREPARATION COMPLETE")

    print("API calls: 0")

    print("Original research files modified: 0")

    print("=" * 65)


if __name__ == "__main__":

    main()