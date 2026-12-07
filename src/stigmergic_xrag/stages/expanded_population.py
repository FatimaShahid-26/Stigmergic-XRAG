"""Expanded historical population and training-only preprocessing / weighted LR.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 208; execution_count=23
#cell 192

expanded_pool = original_df.copy()

for column in [
    "prediction_date",
    "outcome_date",
    "outcome_deadline"
]:

    expanded_pool[column] = pd.to_datetime(
        expanded_pool[column],
        errors="raise"
    )

expanded_pool["prediction_year"] = (
    expanded_pool["prediction_date"].dt.year
)

expanded_pool["outcome_year"] = (
    expanded_pool["outcome_date"].dt.year
)

expanded_pool["outcome_duration_days"] = (
    expanded_pool["outcome_date"]
    - expanded_pool["prediction_date"]
).dt.days

assert len(expanded_pool) == 1654

assert expanded_pool["company_id"].is_unique

annual_population = (
    expanded_pool.groupby("prediction_year")
    .agg(
        companies=("company_id", "size"),

        failures=(
            "label",
            lambda x: x.eq(0).sum()
        ),

        successes=(
            "label",
            lambda x: x.eq(1).sum()
        )
    )
    .reset_index()
)

display(annual_population)

print("Total companies:", len(expanded_pool))

print(
    "Previously excluded companies:",
    len(expanded_pool) - 239 - 407
)

annual_population.to_csv(
    DEVELOPMENT_DIR / "expanded_population_audit.csv",
    index=False
)


# Original notebook index 288; execution_count=102
REVISED_DIR = (
    PROJECT_DIR / "results/revised_evaluation"
)

REVISED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EVALUATION_CUTOFF = pd.Timestamp("2010-01-01")

revised_train = expanded_pool[
    expanded_pool["prediction_date"].lt(
        EVALUATION_CUTOFF
    )
    &
    expanded_pool["outcome_date"].lt(
        EVALUATION_CUTOFF
    )
].copy()

revised_test = expanded_pool[
    expanded_pool["company_id"].isin(
        REVISED_EVALUATION_IDS
    )
].copy()

revised_train = revised_train.sort_values(
    ["prediction_date", "company_id"]
).reset_index(drop=True)

revised_test = revised_test.sort_values(
    "company_id"
).reset_index(drop=True)

assert len(revised_train) == 630
assert len(revised_test) == 58

assert revised_train["company_id"].is_unique
assert revised_test["company_id"].is_unique

assert set(
    revised_train["company_id"]
).isdisjoint(
    set(revised_test["company_id"])
)

assert (
    revised_train["outcome_date"].max()
    < revised_test["prediction_date"].min()
)

print("Expanded historical population:",
      len(revised_train))

print("Evaluation companies:",
      len(revised_test))

print("\nHistorical outcome distribution:")

display(revised_train["label"].value_counts())

print("\nEvaluation outcome distribution:")

display(revised_test["label"].value_counts())

print("\nPASS: Revised historical population prepared.")


# Original notebook index 289; execution_count=103
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression

train_raw = revised_train[
    ORIGINAL_FEATURES
].to_numpy(dtype=float)

test_raw = revised_test[
    ORIGINAL_FEATURES
].to_numpy(dtype=float)

assert not np.isinf(train_raw).any()
assert not np.isinf(test_raw).any()

assert np.all(
    train_raw[~np.isnan(train_raw)] >= 0
)

assert np.all(
    test_raw[~np.isnan(test_raw)] >= 0
)

assert not np.isnan(train_raw).all(axis=0).any()

revised_imputer = SimpleImputer(
    strategy="median"
)

revised_scaler = MinMaxScaler()

train_imputed = revised_imputer.fit_transform(
    np.log1p(train_raw)
)

test_imputed = revised_imputer.transform(
    np.log1p(test_raw)
)

X_revised_train = revised_scaler.fit_transform(
    train_imputed
)

X_revised_test = revised_scaler.transform(
    test_imputed
)

y_revised_train = revised_train[
    "label"
].to_numpy(dtype=int)

revised_feature_model = LogisticRegression(
    class_weight="balanced",
    C=1.0,
    max_iter=2000,
    random_state=SEED
)

revised_feature_model.fit(
    X_revised_train,
    y_revised_train
)

importance = np.abs(
    revised_feature_model.coef_[0]
)

assert importance.sum() > 0

revised_feature_weights = (
    0.80 * importance / importance.sum()
    + 0.20 / len(ORIGINAL_FEATURES)
)

assert np.isclose(
    revised_feature_weights.sum(),
    1.0
)

assert X_revised_train.shape == (630, 8)
assert X_revised_test.shape == (58, 8)

assert np.isfinite(X_revised_train).all()
assert np.isfinite(X_revised_test).all()

revised_importance_df = pd.DataFrame({
    "feature": ORIGINAL_FEATURES,
    "coefficient": revised_feature_model.coef_[0],
    "predictive_weight": revised_feature_weights
})

display(
    revised_importance_df.sort_values(
        "predictive_weight",
        ascending=False
    ).round(4)
)

revised_importance_df.to_csv(
    REVISED_DIR / "revised_feature_importance.csv",
    index=False
)

print("Training dimensions:", X_revised_train.shape)
print("Evaluation dimensions:", X_revised_test.shape)

print("\nPASS: Revised preprocessing completed.")
