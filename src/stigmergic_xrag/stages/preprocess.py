"""Chronological split and train-only P1/P2/P3 preprocessing.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 86; execution_count=92
import pandas as pd
import numpy as np
import json
import joblib

original_df = pd.read_csv(
    FEATURE_DIR / "original_features_raw.csv"
)

funding_df = pd.read_csv(
    FEATURE_DIR / "funding_features_raw.csv"
)

quality_df = pd.read_csv(
    FEATURE_DIR / "feature_quality_indicators.csv"
)

date_columns = [
    "prediction_date",
    "outcome_date",
    "outcome_deadline"
]

for df in [original_df, funding_df]:

    for column in date_columns:

        df[column] = pd.to_datetime(
            df[column],
            errors="raise"
        )

    assert df["company_id"].is_unique

    assert len(df) == 1654

pd.testing.assert_frame_equal(
    original_df[METADATA_COLUMNS],
    funding_df[METADATA_COLUMNS]
)

assert quality_df["company_id"].is_unique

assert set(quality_df["company_id"]) == set(
    original_df["company_id"]
)

print("Original features:", original_df.shape)
print("Funding features:", funding_df.shape)
print("Quality indicators:", quality_df.shape)

print("\nPASS: Both feature configurations are aligned.")


# Original notebook index 87; execution_count=93
TEST_START = pd.Timestamp("2010-01-01")
TEST_END = pd.Timestamp("2011-01-01")

SPLIT_DIR = PROJECT_DIR / "data/splits/primary_2013"

SPLIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

split_manifest = original_df[
    METADATA_COLUMNS
].copy()

train_mask = (
    split_manifest["prediction_date"].lt(TEST_START)

    & split_manifest["outcome_deadline"].lt(TEST_START)

    & split_manifest["outcome_date"].lt(TEST_START)
)

test_mask = (
    split_manifest["prediction_date"].ge(TEST_START)

    & split_manifest["prediction_date"].lt(TEST_END)
)

split_manifest["split"] = "excluded"

split_manifest.loc[
    train_mask, "split"
] = "train"

split_manifest.loc[
    test_mask, "split"
] = "test"

assert not (train_mask & test_mask).any()

split_summary = pd.crosstab(

    split_manifest["split"],

    split_manifest["label"],

    margins=True

)

display(split_summary)

train_ids = set(
    split_manifest.loc[
        split_manifest["split"].eq("train"),
        "company_id"
    ]
)

test_ids = set(
    split_manifest.loc[
        split_manifest["split"].eq("test"),
        "company_id"
    ]
)

assert train_ids.isdisjoint(test_ids)

print("Training companies:", len(train_ids))
print("Testing companies:", len(test_ids))

split_manifest.to_csv(
    SPLIT_DIR / "split_manifest.csv",
    index=False
)


# Original notebook index 88; execution_count=94
train_metadata = split_manifest[
    split_manifest["split"].eq("train")
].copy()

test_metadata = split_manifest[
    split_manifest["split"].eq("test")
].copy()

assert len(train_metadata) > 0
assert len(test_metadata) > 0

assert train_metadata["label"].nunique() == 2
assert test_metadata["label"].nunique() == 2

assert (
    train_metadata["outcome_deadline"].max()
    < test_metadata["prediction_date"].min()
)

assert (
    train_metadata["outcome_date"].max()
    < test_metadata["prediction_date"].min()
)

print("TRAINING POPULATION")

print(
    "Earliest prediction:",
    train_metadata["prediction_date"].min()
)

print(
    "Latest prediction:",
    train_metadata["prediction_date"].max()
)

print(
    "Latest matured deadline:",
    train_metadata["outcome_deadline"].max()
)

display(
    train_metadata["label"].value_counts()
)

print("\nTEST POPULATION")

print(
    "Earliest prediction:",
    test_metadata["prediction_date"].min()
)

print(
    "Latest prediction:",
    test_metadata["prediction_date"].max()
)

display(
    test_metadata["label"].value_counts()
)

print("\nPASS: No chronological split overlap.")
print("PASS: Training outcome windows matured before testing.")


# Original notebook index 89; execution_count=95
peer_availability_records = []

for row in test_metadata.itertuples(index=False):

    eligible_peers = train_metadata[

        train_metadata["prediction_date"].lt(
            row.prediction_date
        )

        & train_metadata["outcome_date"].lt(
            row.prediction_date
        )

        & train_metadata["outcome_deadline"].lt(
            row.prediction_date
        )

        & train_metadata["company_id"].ne(
            row.company_id
        )
    ]

    peer_availability_records.append({

        "company_id": row.company_id,

        "prediction_date": row.prediction_date,

        "eligible_peers": len(eligible_peers),

        "success_peers":
            eligible_peers["label"].eq(1).sum(),

        "failure_peers":
            eligible_peers["label"].eq(0).sum(),

        "supports_top_50":
            len(eligible_peers) >= CANDIDATE_K
    })

peer_availability = pd.DataFrame(
    peer_availability_records
)

display(
    peer_availability[
        [
            "eligible_peers",
            "success_peers",
            "failure_peers"
        ]
    ].describe()
)

print(
    "Queries supporting Top-50:",
    peer_availability["supports_top_50"].sum(),
    "/",
    len(peer_availability)
)

peer_availability.to_csv(
    AUDIT_DIR / "peer_availability.csv",
    index=False
)


# Original notebook index 90; execution_count=96
feature_configurations = {

    "original": {
        "data": original_df,
        "features": ORIGINAL_FEATURES
    },

    "funding": {
        "data": funding_df,
        "features": FUNDING_FEATURES
    }
}

raw_splits = {}

for name, configuration in feature_configurations.items():

    df = configuration["data"]

    columns = configuration["features"]

    train_df = df[
        df["company_id"].isin(train_ids)
    ].sort_values("company_id").reset_index(drop=True)

    test_df = df[
        df["company_id"].isin(test_ids)
    ].sort_values("company_id").reset_index(drop=True)

    raw_splits[name] = {

        "train_metadata":
            train_df[METADATA_COLUMNS].copy(),

        "test_metadata":
            test_df[METADATA_COLUMNS].copy(),

        "X_train":
            train_df[columns].copy(),

        "X_test":
            test_df[columns].copy(),

        "y_train":
            train_df["label"].to_numpy(),

        "y_test":
            test_df["label"].to_numpy()
    }

    assert len(columns) == 8

    assert not set(columns).intersection(
        METADATA_COLUMNS
    )

    print(f"\n{name.upper()} CONFIGURATION")

    print(
        "Training shape:",
        raw_splits[name]["X_train"].shape
    )

    print(
        "Testing shape:",
        raw_splits[name]["X_test"].shape
    )

    print("\nTraining feature missingness:")

    display(
        raw_splits[name]["X_train"]
        .isna().mean().mul(100).round(2)
    )


# Original notebook index 91; execution_count=97
import matplotlib.pyplot as plt
import seaborn as sns

for name, split in raw_splits.items():

    correlations = split["X_train"].corr(
        method="spearman"
    )

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlations,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True
    )

    plt.title(
        f"Training Feature Correlations — {name}"
    )

    plt.tight_layout()
    plt.show()

    correlations.to_csv(
        AUDIT_DIR / f"{name}_training_correlations.csv"
    )

    high_corr_pairs = []

    for i in range(len(correlations.columns)):

        for j in range(i + 1, len(correlations.columns)):

            correlation = correlations.iloc[i, j]

            if pd.notna(correlation) and abs(correlation) >= 0.85:

                high_corr_pairs.append({

                    "feature_1": correlations.columns[i],

                    "feature_2": correlations.columns[j],

                    "correlation": correlation
                })

    print("\nHighly correlated feature pairs:")

    display(pd.DataFrame(high_corr_pairs))


# Original notebook index 92; execution_count=98
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler
)
from sklearn.impute import (
    SimpleImputer,
    KNNImputer
)


def build_preprocessor(configuration):

    if configuration == "P1":

        return Pipeline([

            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True
                )
            ),

            (
                "scaler",
                MinMaxScaler()
            )
        ])

    elif configuration == "P2":

        return Pipeline([

            (
                "log_transform",
                FunctionTransformer(np.log1p)
            ),

            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True
                )
            ),

            (
                "scaler",
                MinMaxScaler()
            )
        ])

    elif configuration == "P3":

        return Pipeline([

            (
                "log_transform",
                FunctionTransformer(np.log1p)
            ),

            # Scale before KNN so that features
            # with different magnitudes do not
            # dominate imputation distances.
            (
                "initial_scaler",
                MinMaxScaler()
            ),

            (
                "imputer",
                KNNImputer(
                    n_neighbors=5,
                    weights="distance",
                    keep_empty_features=True
                )
            ),

            (
                "final_scaler",
                MinMaxScaler()
            )
        ])

    else:

        raise ValueError(
            f"Unknown configuration: {configuration}"
        )


print("Preprocessing pipelines initialized.")

for config in ["P1", "P2", "P3"]:

    print(f"\n{config}:")

    print(build_preprocessor(config))


# Original notebook index 93; execution_count=99
processed_splits = {}

preprocessing_summary = []

for feature_name, split in raw_splits.items():

    processed_splits[feature_name] = {}

    X_train_raw = split["X_train"]
    X_test_raw = split["X_test"]

    for config in ["P1", "P2", "P3"]:

        preprocessor = build_preprocessor(config)

        # Learn exclusively from training data.
        X_train_processed = preprocessor.fit_transform(
            X_train_raw
        )

        # Transform testing data without fitting.
        X_test_processed = preprocessor.transform(
            X_test_raw
        )

        processed_splits[feature_name][config] = {

            "preprocessor": preprocessor,

            "X_train": X_train_processed,

            "X_test": X_test_processed,

            "y_train": split["y_train"],

            "y_test": split["y_test"],

            "train_metadata": split["train_metadata"],

            "test_metadata": split["test_metadata"],

            "feature_names": list(
                X_train_raw.columns
            )
        }

        preprocessing_summary.append({

            "feature_set": feature_name,

            "configuration": config,

            "training_records":
                len(X_train_processed),

            "testing_records":
                len(X_test_processed),

            "dimensions":
                X_train_processed.shape[1],

            "training_missing":
                np.isnan(X_train_processed).sum(),

            "testing_missing":
                np.isnan(X_test_processed).sum(),

            "training_min":
                X_train_processed.min(),

            "training_max":
                X_train_processed.max(),

            "testing_min":
                X_test_processed.min(),

            "testing_max":
                X_test_processed.max()
        })

preprocessing_audit = pd.DataFrame(
    preprocessing_summary
)

display(preprocessing_audit)

preprocessing_audit.to_csv(
    AUDIT_DIR / "preprocessing_audit.csv",
    index=False
)


# Original notebook index 94; execution_count=100
for feature_name, configurations in processed_splits.items():

    for config, data in configurations.items():

        X_train = data["X_train"]

        X_test = data["X_test"]

        assert X_train.shape[1] == 8

        assert X_test.shape[1] == 8

        assert np.isfinite(X_train).all()

        assert np.isfinite(X_test).all()

        assert len(X_train) == len(data["y_train"])

        assert len(X_test) == len(data["y_test"])

        assert np.all(X_train >= -1e-8)

        assert np.all(X_train <= 1 + 1e-8)

        print(
            f"PASS: {feature_name} / {config}"
        )

print("\nAll preprocessing integrity checks passed.")


# Original notebook index 95; execution_count=101
range_audit_records = []

for feature_name, configurations in processed_splits.items():

    for config, data in configurations.items():

        X_test = data["X_test"]

        for idx, feature in enumerate(
            data["feature_names"]
        ):

            values = X_test[:, idx]

            range_audit_records.append({

                "feature_set": feature_name,

                "configuration": config,

                "feature": feature,

                "below_zero":
                    int((values < -1e-8).sum()),

                "above_one":
                    int((values > 1 + 1e-8).sum()),

                "minimum":
                    float(values.min()),

                "maximum":
                    float(values.max())
            })

range_audit = pd.DataFrame(
    range_audit_records
)

display(range_audit)

range_audit.to_csv(
    AUDIT_DIR / "test_feature_range_audit.csv",
    index=False
)


# Original notebook index 96; execution_count=102
MODEL_DIR = PROJECT_DIR / "models/preprocessing"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for feature_name, configurations in processed_splits.items():

    for config, data in configurations.items():

        output_dir = (
            SPLIT_DIR / feature_name / config
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        np.save(
            output_dir / "X_train.npy",
            data["X_train"]
        )

        np.save(
            output_dir / "X_test.npy",
            data["X_test"]
        )

        np.save(
            output_dir / "y_train.npy",
            data["y_train"]
        )

        np.save(
            output_dir / "y_test.npy",
            data["y_test"]
        )

        data["train_metadata"].to_csv(
            output_dir / "train_metadata.csv",
            index=False
        )

        data["test_metadata"].to_csv(
            output_dir / "test_metadata.csv",
            index=False
        )

        joblib.dump(

            data["preprocessor"],

            MODEL_DIR /
            f"{feature_name}_{config}.joblib"
        )

        with open(
            output_dir / "feature_names.json",
            "w"
        ) as file:

            json.dump(
                data["feature_names"],
                file,
                indent=4
            )

        print(
            f"Saved: {feature_name}/{config}"
        )

print("\nAll preprocessing artifacts saved successfully.")
