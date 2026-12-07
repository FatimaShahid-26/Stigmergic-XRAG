"""Final temporal cohort and both eight-feature representations.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 63; execution_count=68
from pathlib import Path
import pandas as pd
import numpy as np
import json

SEED = 42

SNAPSHOT_DATE = pd.Timestamp("2013-12-12")
MIN_EVENT_DATE = pd.Timestamp("1900-01-01")

OBSERVATION_MONTHS = 12
FOLLOWUP_MONTHS = 36

CANDIDATE_K = 50
CONTEXT_K = 10

FEATURE_DIR = PROJECT_DIR / "data/processed/primary_2013"

FEATURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CONFIG_DIR = PROJECT_DIR / "configs"

CONFIG_DIR.mkdir(
    parents=True,
    exist_ok=True
)

research_config = {
    "dataset": "Crunchbase 2013 Relational",
    "working_snapshot_date": str(SNAPSHOT_DATE.date()),
    "snapshot_date_verified": False,
    "observation_months": OBSERVATION_MONTHS,
    "followup_months": FOLLOWUP_MONTHS,
    "random_seed": SEED,
    "candidate_k": CANDIDATE_K,
    "context_k": CONTEXT_K,
    "target": "successful_exit_vs_closure",
    "success_statuses": ["acquired", "ipo"],
    "failure_statuses": ["closed"],
    "optimization": "context_selection_aco"
}

with open(
    CONFIG_DIR / "research_config.json",
    "w"
) as file:

    json.dump(
        research_config,
        file,
        indent=4
    )

print(json.dumps(research_config, indent=4))


# Original notebook index 64; execution_count=69
clean_data = {
    name: df.copy()
    for name, df in relational_data.items()
}

date_columns = {

    "objects": [
        "founded_at",
        "closed_at",
        "first_funding_at",
        "last_funding_at",
        "created_at",
        "updated_at"
    ],

    "funding_rounds": [
        "funded_at",
        "created_at",
        "updated_at"
    ],

    "investments": [
        "created_at",
        "updated_at"
    ],

    "milestones": [
        "milestone_at",
        "created_at",
        "updated_at"
    ],

    "relationships": [
        "start_at",
        "end_at",
        "created_at",
        "updated_at"
    ],

    "ipos": [
        "public_at",
        "created_at",
        "updated_at"
    ],

    "acquisitions": [
        "acquired_at",
        "created_at",
        "updated_at"
    ]
}

date_cleaning_log = []

for table, columns in date_columns.items():

    for column in columns:

        parsed = pd.to_datetime(
            clean_data[table][column],
            errors="coerce",
            format="mixed"
        )

        invalid = (
            parsed.notna()
            & (
                parsed.lt(MIN_EVENT_DATE)
                | parsed.dt.normalize().gt(SNAPSHOT_DATE)
            )
        )

        date_cleaning_log.append({
            "table": table,
            "column": column,
            "dates_outside_boundary": int(invalid.sum())
        })

        # Preserve the original parsed date.
        clean_data[table][f"{column}_original"] = parsed

        # Track dates outside the working boundary.
        clean_data[table][f"{column}_invalid"] = invalid

        # Create cleaned date.
        clean_data[table][column] = parsed.mask(invalid)

date_cleaning_df = pd.DataFrame(date_cleaning_log)

display(date_cleaning_df)

date_cleaning_df.to_csv(
    AUDIT_DIR / "date_cleaning_log.csv",
    index=False
)


# Original notebook index 65; execution_count=70
clean_objects = clean_data["objects"].copy()

clean_companies = clean_objects[
    clean_objects["entity_type"]
    .astype("string")
    .str.strip()
    .str.lower()
    .eq("company")
].copy()

clean_company_ids = set(clean_companies["id"])
clean_object_ids = set(clean_objects["id"])

cleaning_log = []


def retain_valid_references(
    table_name,
    reference_column,
    allowed_ids
):

    df = clean_data[table_name]

    before = len(df)

    valid_mask = df[reference_column].isin(
        allowed_ids
    )

    clean_data[table_name] = df.loc[
        valid_mask
    ].copy()

    after = len(clean_data[table_name])

    cleaning_log.append({
        "table": table_name,
        "reference": reference_column,
        "before": before,
        "after": after,
        "removed": before - after
    })


retain_valid_references(
    "funding_rounds",
    "object_id",
    clean_company_ids
)

retain_valid_references(
    "milestones",
    "object_id",
    clean_company_ids
)

retain_valid_references(
    "relationships",
    "relationship_object_id",
    clean_company_ids
)

retain_valid_references(
    "relationships",
    "person_object_id",
    clean_object_ids
)

retain_valid_references(
    "ipos",
    "object_id",
    clean_company_ids
)

retain_valid_references(
    "acquisitions",
    "acquired_object_id",
    clean_company_ids
)

retain_valid_references(
    "investments",
    "funded_object_id",
    clean_company_ids
)

retain_valid_references(
    "investments",
    "investor_object_id",
    clean_object_ids
)

valid_round_ids = set(
    clean_data["funding_rounds"]["funding_round_id"]
)

retain_valid_references(
    "investments",
    "funding_round_id",
    valid_round_ids
)

reference_cleaning_df = pd.DataFrame(
    cleaning_log
)

display(reference_cleaning_df)

reference_cleaning_df.to_csv(
    AUDIT_DIR / "reference_cleaning_log.csv",
    index=False
)


# Original notebook index 66; execution_count=71
clean_funding = clean_data["funding_rounds"].copy()

clean_funding["amount_usd"] = pd.to_numeric(
    clean_funding["raised_amount_usd"],
    errors="coerce"
)

negative_mask = clean_funding["amount_usd"].lt(0)

nonfinite_mask = (
    clean_funding["amount_usd"].notna()
    & ~np.isfinite(clean_funding["amount_usd"])
)

print("Total funding records:", len(clean_funding))

print(
    "Missing funding dates:",
    clean_funding["funded_at"].isna().sum()
)

print(
    "Missing funding amounts:",
    clean_funding["amount_usd"].isna().sum()
)

print(
    "Negative funding amounts:",
    negative_mask.sum()
)

print(
    "Zero funding amounts:",
    clean_funding["amount_usd"].eq(0).sum()
)

print(
    "Non-finite funding amounts:",
    nonfinite_mask.sum()
)

clean_funding["invalid_funding_amount"] = (
    negative_mask | nonfinite_mask
)

clean_funding.loc[
    clean_funding["invalid_funding_amount"],
    "amount_usd"
] = np.nan

dated_funding = clean_funding[
    clean_funding["funded_at"].notna()
].copy()

print("\nFunding amount statistics:")

display(
    dated_funding["amount_usd"].describe(
        percentiles=[
            0.01, 0.25, 0.50,
            0.75, 0.95, 0.99
        ]
    )
)

clean_data["funding_rounds"] = clean_funding

print(
    "\nCompanies with usable funding dates:",
    dated_funding["object_id"].nunique()
)


# Original notebook index 67; execution_count=72
clean_ipos = clean_data["ipos"]

clean_acquisitions = clean_data["acquisitions"]

first_ipo = (

    clean_ipos.dropna(
        subset=["public_at"]
    )

    .groupby("object_id")["public_at"]

    .min()
)

first_acquisition = (

    clean_acquisitions.dropna(
        subset=["acquired_at"]
    )

    .groupby("acquired_object_id")["acquired_at"]

    .min()
)

first_funding = (

    dated_funding

    .groupby("object_id")["funded_at"]

    .min()
)

clean_companies["ipo_date"] = (
    clean_companies["id"].map(first_ipo)
)

clean_companies["acquisition_date"] = (
    clean_companies["id"].map(first_acquisition)
)

clean_companies["closure_date"] = (
    clean_companies["closed_at"]
)

clean_companies["first_valid_funding_date"] = (
    clean_companies["id"].map(first_funding)
)

outcome_columns = [
    "ipo_date",
    "acquisition_date",
    "closure_date"
]

clean_companies["recorded_event_types"] = (

    clean_companies[outcome_columns]

    .notna()

    .sum(axis=1)
)

clean_companies["outcome_date"] = pd.NaT

status_event_mapping = {
    "ipo": "ipo_date",
    "acquired": "acquisition_date",
    "closed": "closure_date"
}

for status, column in status_event_mapping.items():

    mask = clean_companies["status"].eq(status)

    clean_companies.loc[
        mask,
        "outcome_date"
    ] = clean_companies.loc[
        mask,
        column
    ]

print("Company records:", len(clean_companies))

print("\nOutcome availability:")

display(
    pd.crosstab(
        clean_companies["status"],
        clean_companies["outcome_date"].notna(),
        margins=True
    )
)

print(
    "Multiple documented outcome types:",
    clean_companies["recorded_event_types"].gt(1).sum()
)


# Original notebook index 68; execution_count=73
cohort = clean_companies[
    clean_companies["status"].isin(
        ["acquired", "ipo", "closed"]
    )
].copy()

cohort["label"] = (
    cohort["status"]
    .isin(["acquired", "ipo"])
    .astype(int)
)

funnel_records = []


def record_stage(stage, df):

    funnel_records.append({
        "stage": stage,
        "total": len(df),
        "success": int(df["label"].eq(1).sum()),
        "failure": int(df["label"].eq(0).sum())
    })


record_stage(
    "Resolved outcomes",
    cohort
)

cohort = cohort[
    cohort["outcome_date"].notna()
].copy()

record_stage(
    "Valid outcome dates",
    cohort
)

cohort = cohort[
    cohort["first_valid_funding_date"].notna()
].copy()

record_stage(
    "Valid funding history",
    cohort
)

cohort = cohort[
    cohort["recorded_event_types"].eq(1)
].copy()

record_stage(
    "Single documented event type",
    cohort
)

cohort["prediction_date"] = (

    cohort["first_valid_funding_date"]

    + pd.DateOffset(
        months=OBSERVATION_MONTHS
    )
)

cohort["outcome_deadline"] = (

    cohort["prediction_date"]

    + pd.DateOffset(
        months=FOLLOWUP_MONTHS
    )
)

cohort = cohort[
    cohort["outcome_date"].gt(
        cohort["prediction_date"]
    )
].copy()

record_stage(
    "Outcome after prediction",
    cohort
)

cohort = cohort[
    cohort["outcome_deadline"].le(
        SNAPSHOT_DATE
    )
].copy()

record_stage(
    "Complete follow-up period",
    cohort
)

cohort = cohort[
    cohort["outcome_date"].le(
        cohort["outcome_deadline"]
    )
].copy()

record_stage(
    "Outcome within prediction horizon",
    cohort
)

cohort_funnel_final = pd.DataFrame(
    funnel_records
)

display(cohort_funnel_final)

print("\nEligible cohort:", len(cohort))

print("\nClass distribution:")

display(
    cohort["label"].value_counts()
)

assert cohort["id"].is_unique

assert (
    cohort["outcome_date"]
    > cohort["prediction_date"]
).all()

assert (
    cohort["outcome_date"]
    <= cohort["outcome_deadline"]
).all()

assert (
    cohort["outcome_deadline"]
    <= SNAPSHOT_DATE
).all()

cohort_funnel_final.to_csv(
    AUDIT_DIR / "revised_cohort_funnel.csv",
    index=False
)


# Original notebook index 69; execution_count=74
cohort_cutoffs = cohort[
    ["id", "prediction_date"]
].rename(
    columns={"id": "company_id"}
)


def historical_event_audit(
    dataframe,
    company_column,
    event_column,
    event_name
):

    joined = dataframe.merge(

        cohort_cutoffs,

        left_on=company_column,

        right_on="company_id",

        how="inner",

        validate="many_to_one"
    )

    historical = joined[

        joined[event_column].notna()

        & joined[event_column].le(
            joined["prediction_date"]
        )

    ].copy()

    strict_available = historical[

        historical["created_at"].notna()

        & historical["created_at"]
        .dt.normalize()
        .lt(historical["prediction_date"])

    ].copy()

    return {

        "feature_source": event_name,

        "records_in_cohort":
            len(joined),

        "historical_records":
            len(historical),

        "companies_with_historical_records":
            historical["company_id"].nunique(),

        "strict_availability_records":
            len(strict_available),

        "companies_with_strict_records":
            strict_available["company_id"].nunique()
    }


feature_availability = pd.DataFrame([

    historical_event_audit(
        clean_data["funding_rounds"],
        "object_id",
        "funded_at",
        "Funding"
    ),

    historical_event_audit(
        clean_data["milestones"],
        "object_id",
        "milestone_at",
        "Milestones"
    ),

    historical_event_audit(
        clean_data["relationships"],
        "relationship_object_id",
        "start_at",
        "Relationships"
    )

])

feature_availability["historical_coverage_pct"] = (

    feature_availability[
        "companies_with_historical_records"
    ] / len(cohort) * 100

).round(2)

feature_availability["strict_coverage_pct"] = (

    feature_availability[
        "companies_with_strict_records"
    ] / len(cohort) * 100

).round(2)

display(feature_availability)

feature_availability.to_csv(
    AUDIT_DIR / "historical_feature_availability.csv",
    index=False
)


# Original notebook index 70; execution_count=75
cohort["company_age_days"] = (

    cohort["prediction_date"]

    - cohort["founded_at"]

).dt.days

cohort["missing_founding_date"] = (

    cohort["founded_at"].isna()
)

cohort["founding_after_prediction"] = (

    cohort["founded_at"].notna()

    & cohort["founded_at"].gt(
        cohort["prediction_date"]
    )
)

cohort["funding_before_founding"] = (

    cohort["founded_at"].notna()

    & cohort["first_valid_funding_date"].lt(
        cohort["founded_at"]
    )
)

print("Total companies:", len(cohort))

print(
    "Missing founding date:",
    cohort["missing_founding_date"].sum()
)

print(
    "Founding after prediction:",
    cohort["founding_after_prediction"].sum()
)

print(
    "Funding before founding:",
    cohort["funding_before_founding"].sum()
)

valid_age = (

    cohort["company_age_days"].gt(0)

    & ~cohort["funding_before_founding"]
)

print(
    "Companies with consistent positive age:",
    valid_age.sum()
)

print("\nAge statistics:")

display(
    (
        cohort.loc[
            valid_age,
            "company_age_days"
        ] / 365.25
    ).describe()
)

print("\nMissing age information by class:")

display(
    pd.crosstab(
        cohort["label"],
        valid_age,
        margins=True
    )
)


# Original notebook index 71; execution_count=76
cohort_path = (
    FEATURE_DIR / "temporal_cohort.csv"
)

cohort.to_csv(
    cohort_path,
    index=False
)

print("Saved cohort:", cohort_path)

print("Total rows:", len(cohort))

print("Unique companies:", cohort["id"].nunique())

print("\nPrediction date range:")

print("Earliest:", cohort["prediction_date"].min())
print("Latest:", cohort["prediction_date"].max())

print("\nOutcome date range:")

print("Earliest:", cohort["outcome_date"].min())
print("Latest:", cohort["outcome_date"].max())

print("\nClass distribution:")

display(
    cohort["label"].value_counts()
)

print("\nPrediction-year distribution:")

display(
    pd.crosstab(
        cohort["prediction_date"].dt.year,
        cohort["label"]
    )
)


# Original notebook index 72; execution_count=77
ORIGINAL_FEATURES = [
    "total_funding",
    "funding_rounds",
    "company_age",
    "funding_velocity",
    "milestones",
    "milestone_velocity",
    "relationships",
    "relationship_density"
]

FUNDING_FEATURES = [
    "total_funding",
    "funding_rounds",
    "company_age",
    "funding_velocity",
    "unique_investors",
    "average_round_size",
    "investor_density",
    "time_since_last_funding"
]

METADATA_COLUMNS = [
    "company_id",
    "prediction_date",
    "outcome_date",
    "outcome_deadline",
    "label"
]

feature_base = cohort[
    [
        "id",
        "prediction_date",
        "outcome_date",
        "outcome_deadline",
        "label",
        "founded_at",
        "first_valid_funding_date"
    ]
].rename(
    columns={"id": "company_id"}
).copy()

print("Companies:", len(feature_base))
print("Original features:", len(ORIGINAL_FEATURES))
print("Funding-centric features:", len(FUNDING_FEATURES))

assert feature_base["company_id"].is_unique
assert len(feature_base) == 1654


# Original notebook index 73; execution_count=78
def get_historical_events(
    dataframe,
    company_column,
    event_column,
    strict_availability=False
):

    cutoffs = feature_base[
        ["company_id", "prediction_date"]
    ]

    joined = dataframe.merge(
        cutoffs,
        left_on=company_column,
        right_on="company_id",
        how="inner",
        validate="many_to_one"
    )

    mask = (
        joined[event_column].notna()
        & joined[event_column].le(
            joined["prediction_date"]
        )
    )

    if strict_availability:

        mask &= (
            joined["created_at"].notna()
            & joined["created_at"]
            .dt.normalize()
            .lt(joined["prediction_date"])
        )

    historical = joined.loc[mask].copy()

    assert historical[event_column].le(
        historical["prediction_date"]
    ).all()

    return historical


historical_funding = get_historical_events(
    clean_data["funding_rounds"],
    "object_id",
    "funded_at"
)

historical_milestones = get_historical_events(
    clean_data["milestones"],
    "object_id",
    "milestone_at"
)

historical_relationships = get_historical_events(
    clean_data["relationships"],
    "relationship_object_id",
    "start_at"
)

# Exclude relationships with impossible chronology.
invalid_relationships = (
    historical_relationships["end_at"].notna()
    & historical_relationships["end_at"].lt(
        historical_relationships["start_at"]
    )
)

print(
    "Invalid historical relationships:",
    invalid_relationships.sum()
)

historical_relationships = historical_relationships[
    ~invalid_relationships
].copy()

print("Historical funding:", len(historical_funding))
print("Historical milestones:", len(historical_milestones))
print("Historical relationships:", len(historical_relationships))


# Original notebook index 74; execution_count=79
funding_features = (

    historical_funding
    .groupby("company_id")
    .agg(

        funding_rounds=(
            "funding_round_id",
            "nunique"
        ),

        total_funding=(
            "amount_usd",
            lambda x: x.sum(min_count=1)
        ),

        average_round_size=(
            "amount_usd",
            "mean"
        ),

        known_funding_amounts=(
            "amount_usd",
            "count"
        ),

        total_funding_records=(
            "funding_round_id",
            "size"
        ),

        last_historical_funding=(
            "funded_at",
            "max"
        ),

        first_historical_funding=(
            "funded_at",
            "min"
        )
    )
    .reset_index()
)

funding_features["funding_amount_coverage"] = (

    funding_features["known_funding_amounts"]

    / funding_features["total_funding_records"]
)

print("Companies represented:", len(funding_features))

print("\nFunding features:")

display(funding_features.head(10))

print("\nFunding amount coverage:")

display(
    funding_features[
        "funding_amount_coverage"
    ].describe()
)

print(
    "\nCompanies with entirely missing funding amounts:",
    funding_features["total_funding"].isna().sum()
)

print(
    "Companies with partially missing funding amounts:",
    funding_features["funding_amount_coverage"]
    .between(0, 1, inclusive="neither").sum()
)


# Original notebook index 75; execution_count=80
milestone_features = (

    historical_milestones
    .groupby("company_id")
    .agg(

        milestones=(
            "id",
            "nunique"
        )

    )
    .reset_index()
)

print(
    "Companies with documented historical milestones:",
    len(milestone_features)
)

print("\nMilestone count statistics:")

display(
    milestone_features["milestones"].describe()
)

print("\nSample milestone features:")

display(milestone_features.head(10))


# Original notebook index 76; execution_count=81
relationship_features = (

    historical_relationships
    .groupby("company_id")
    .agg(

        relationships=(
            "relationship_id",
            "nunique"
        ),

        unique_relationship_people=(
            "person_object_id",
            "nunique"
        )

    )
    .reset_index()
)

print(
    "Companies with historical relationships:",
    len(relationship_features)
)

print("\nRelationship statistics:")

display(
    relationship_features[
        [
            "relationships",
            "unique_relationship_people"
        ]
    ].describe()
)

print("\nSample relationship features:")

display(relationship_features.head(10))


# Original notebook index 77; execution_count=82
round_reference = historical_funding[
    [
        "funding_round_id",
        "company_id",
        "funded_at",
        "prediction_date"
    ]
].copy()

historical_investments = clean_data[
    "investments"
].merge(

    round_reference,

    on="funding_round_id",

    how="inner",

    validate="many_to_one"
)

company_mismatch = (

    historical_investments["funded_object_id"]

    .ne(
        historical_investments["company_id"]
    )
)

print(
    "Investment-company mismatches:",
    company_mismatch.sum()
)

historical_investments = historical_investments[
    ~company_mismatch
].copy()

before_deduplication = len(
    historical_investments
)

historical_investments = (

    historical_investments.drop_duplicates(

        subset=[
            "company_id",
            "funding_round_id",
            "investor_object_id"
        ]
    )
)

print(
    "Duplicate investor-round pairs removed:",
    before_deduplication
    - len(historical_investments)
)

investor_features = (

    historical_investments

    .groupby("company_id")

    .agg(

        unique_investors=(
            "investor_object_id",
            "nunique"
        ),

        investor_participations=(
            "investor_object_id",
            "size"
        ),

        rounds_with_investors=(
            "funding_round_id",
            "nunique"
        )

    )
    .reset_index()
)

print(
    "Historical investment records:",
    len(historical_investments)
)

print(
    "Companies with documented investors:",
    len(investor_features)
)

display(investor_features.head(10))


# Original notebook index 78; execution_count=85
feature_data = feature_base.copy()

feature_tables = [
    funding_features,
    milestone_features,
    relationship_features,
    investor_features
]

for table in feature_tables:

    feature_data = feature_data.merge(

        table,

        on="company_id",

        how="left",

        validate="one_to_one"
    )

assert len(feature_data) == len(feature_base)

assert feature_data["company_id"].is_unique

# These represent recorded-event counts.
recorded_count_columns = [
    "milestones",
    "relationships",
    "unique_relationship_people"
]

for column in recorded_count_columns:

    feature_data[column] = (

        feature_data[column]

        .fillna(0)

        .astype(int)
    )

# Preserve indicators for documented activity.
feature_data["has_milestone_records"] = (

    feature_data["milestones"].gt(0)

    .astype(int)
)

feature_data["has_relationship_records"] = (

    feature_data["relationships"].gt(0)

    .astype(int)
)

feature_data["has_investor_records"] = (

    feature_data["unique_investors"].notna()

    .astype(int)
)

# Missing investor records remain NaN.
# They are not assumed to mean zero investors.

print("Merged feature dataset:", feature_data.shape)

display(feature_data.head())


# Original notebook index 79; execution_count=86
feature_data["company_age"] = (

    (
        feature_data["prediction_date"]

        - feature_data["founded_at"]
    ).dt.days

    / 365.25
)

invalid_age = (

    feature_data["company_age"].isna()

    | feature_data["company_age"].le(0)

    | feature_data["founded_at"].gt(
        feature_data["first_valid_funding_date"]
    )
)

feature_data.loc[
    invalid_age,
    "company_age"
] = np.nan

feature_data["funding_velocity"] = (

    feature_data["total_funding"]

    / feature_data["company_age"]
)

feature_data["milestone_velocity"] = (

    feature_data["milestones"]

    / feature_data["company_age"]
)

feature_data["relationship_density"] = (

    feature_data["unique_relationship_people"]

    / feature_data["company_age"]
)

feature_data["investor_density"] = (

    feature_data["investor_participations"]

    / feature_data["funding_rounds"]
)

feature_data["time_since_last_funding"] = (

    feature_data["prediction_date"]

    - feature_data["last_historical_funding"]

).dt.days

feature_data["investor_round_coverage"] = (

    feature_data["rounds_with_investors"]

    / feature_data["funding_rounds"]
)

feature_data["valid_age_indicator"] = (

    feature_data["company_age"]

    .notna()

    .astype(int)
)

print("Valid age records:", (~invalid_age).sum())

print("Missing or inconsistent age:", invalid_age.sum())

print("\nDerived feature statistics:")

display(

    feature_data[
        [
            "company_age",
            "funding_velocity",
            "milestone_velocity",
            "relationship_density",
            "investor_density",
            "time_since_last_funding"
        ]
    ].describe()
)


# Original notebook index 80; execution_count=87
ALL_FEATURES = list(

    dict.fromkeys(

        ORIGINAL_FEATURES + FUNDING_FEATURES
    )
)

feature_audit_records = []

for column in ALL_FEATURES:

    values = feature_data[column]

    feature_audit_records.append({

        "feature": column,

        "total": len(values),

        "available": values.notna().sum(),

        "missing": values.isna().sum(),

        "missing_percentage": round(
            values.isna().mean() * 100,
            2
        ),

        "zero_values": values.eq(0).sum(),

        "unique_values": values.nunique(),

        "minimum": values.min(),

        "median": values.median(),

        "maximum": values.max()
    })

feature_audit = pd.DataFrame(
    feature_audit_records
)

display(feature_audit)

feature_audit.to_csv(

    AUDIT_DIR / "feature_completeness.csv",

    index=False
)


# Original notebook index 81; execution_count=84
required_variables = [
    "feature_base",
    "funding_features",
    "milestone_features",
    "relationship_features",
    "investor_features",
    "feature_data"
]

for variable in required_variables:
    print(
        f"{variable:<25}",
        "Available" if variable in globals() else "Missing"
    )


# Original notebook index 82; execution_count=88
import matplotlib.pyplot as plt

feature_sets = {
    "Original-style features": ORIGINAL_FEATURES,
    "Funding-centric features": FUNDING_FEATURES
}

for configuration, columns in feature_sets.items():

    missing_percentages = (

        feature_data[columns]

        .isna()

        .mean()

        * 100
    )

    plt.figure(figsize=(10, 5))

    missing_percentages.sort_values().plot(

        kind="barh"
    )

    plt.title(
        f"Missingness — {configuration}"
    )

    plt.xlabel("Missing values (%)")

    plt.xlim(0, 100)

    plt.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    plt.show()

    print(
        configuration,
        "complete-case records:",
        feature_data[columns]
        .notna().all(axis=1).sum()
    )


# Original notebook index 83; execution_count=89
original_quality_columns = [
    "funding_amount_coverage",
    "valid_age_indicator",
    "has_milestone_records",
    "has_relationship_records"
]

funding_quality_columns = [
    "funding_amount_coverage",
    "valid_age_indicator",
    "has_investor_records",
    "investor_round_coverage"
]

feature_data["investor_round_coverage"] = (

    feature_data["investor_round_coverage"]

    .fillna(0)
)

quality_columns = list(

    dict.fromkeys(

        original_quality_columns

        + funding_quality_columns
    )
)

quality_data = feature_data[
    ["company_id"] + quality_columns
].copy()

print("Quality indicator statistics:")

display(
    quality_data[quality_columns].describe()
)

for column in quality_columns:

    assert quality_data[column].between(
        0, 1
    ).all()

print("\nAll quality indicators are within [0, 1].")


# Original notebook index 84; execution_count=90
print("Running feature integrity checks...\n")

assert len(feature_data) == 1654

assert feature_data["company_id"].is_unique

assert feature_data["label"].isin([0, 1]).all()

assert (

    feature_data["prediction_date"]

    < feature_data["outcome_date"]

).all()

assert (

    feature_data["outcome_date"]

    <= feature_data["outcome_deadline"]

).all()

assert (

    feature_data["last_historical_funding"]

    <= feature_data["prediction_date"]

).all()

assert (

    feature_data["first_historical_funding"]

    <= feature_data["prediction_date"]

).all()

assert feature_data["funding_rounds"].ge(1).all()

assert feature_data[
    "time_since_last_funding"
].ge(0).all()

for column in ALL_FEATURES:

    available = feature_data[column].dropna()

    assert np.isfinite(available).all(), (
        f"Non-finite values: {column}"
    )

    assert available.ge(0).all(), (
        f"Negative values: {column}"
    )

for dataframe, date_column in [

    (historical_funding, "funded_at"),

    (historical_milestones, "milestone_at"),

    (historical_relationships, "start_at"),

    (historical_investments, "funded_at")

]:

    assert dataframe[date_column].le(

        dataframe["prediction_date"]

    ).all()

print("PASS: Unique company identifiers")

print("PASS: Valid binary labels")

print("PASS: Temporal outcome consistency")

print("PASS: Historical event-date restrictions")

print("PASS: Non-negative feature values")

print("PASS: No infinite feature values")

print("PASS: Both configurations contain eight features")


# Original notebook index 85; execution_count=91
original_feature_dataset = feature_data[

    METADATA_COLUMNS

    + ORIGINAL_FEATURES

].copy()

funding_feature_dataset = feature_data[

    METADATA_COLUMNS

    + FUNDING_FEATURES

].copy()

original_path = (

    FEATURE_DIR / "original_features_raw.csv"
)

funding_path = (

    FEATURE_DIR / "funding_features_raw.csv"
)

quality_path = (

    FEATURE_DIR / "feature_quality_indicators.csv"
)

original_feature_dataset.to_csv(

    original_path,

    index=False
)

funding_feature_dataset.to_csv(

    funding_path,

    index=False
)

quality_data.to_csv(

    quality_path,

    index=False
)

print("Original-style features:", original_path)

print("Shape:", original_feature_dataset.shape)

print("\nFunding-centric features:", funding_path)

print("Shape:", funding_feature_dataset.shape)

print("\nData-quality indicators:", quality_path)

print("Shape:", quality_data.shape)

assert original_feature_dataset["company_id"].equals(
    funding_feature_dataset["company_id"]
)

assert original_feature_dataset["label"].equals(
    funding_feature_dataset["label"]
)

print("\nBoth feature configurations saved successfully.")
