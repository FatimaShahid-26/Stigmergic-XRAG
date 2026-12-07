"""Primary relational dataset audit and provisional cohort analysis.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 23; execution_count=25
def read_csv_robust(file_path, **kwargs):

    encodings = [
        "utf-8-sig",
        "cp1252",
        "latin-1"
    ]

    for encoding in encodings:

        try:

            df = pd.read_csv(
                file_path,
                encoding=encoding,
                low_memory=False,
                **kwargs
            )

            print(
                f"Successfully read {file_path.name}"
                f" using {encoding}"
            )

            return df

        except UnicodeDecodeError:
            continue

    raise ValueError(
        f"Unable to decode {file_path.name}"
    )


# Original notebook index 33; execution_count=37
required_files = [
    "cb_objects.csv",
    "cb_ipos.csv",
    "cb_acquisitions.csv",
    "cb_funding_rounds.csv",
    "cb_investments.csv",
    "cb_milestones.csv",
    "cb_relationships.csv"
]

ntds_files = {}

file_inventory = []

for filename in required_files:

    matches = [
        p for p in NTDS_DIR.rglob(filename)
        if p.is_file() and p.stat().st_size > 0
    ]

    if len(matches) == 1:

        file = matches[0]

        ntds_files[filename] = file

        file_inventory.append({
            "file": filename,
            "available": True,
            "size_MB": round(
                file.stat().st_size / 1024**2, 2
            )
        })

    else:

        file_inventory.append({
            "file": filename,
            "available": False,
            "size_MB": None
        })

ntds_inventory = pd.DataFrame(file_inventory)

display(ntds_inventory)

print(
    "Required files available:",
    len(ntds_files),
    "/",
    len(required_files)
)

assert len(ntds_files) == len(required_files), (
    "Missing or ambiguous dataset files."
)


# Original notebook index 34; execution_count=38
ntds_schemas = {}

for filename, path in ntds_files.items():

    print("\n" + "=" * 70)
    print("FILE:", filename)
    print("=" * 70)

    sample = read_csv_robust(
        path,
        nrows=5
    )

    ntds_schemas[filename] = (
        sample.columns.tolist()
    )

    print("Number of columns:", len(sample.columns))

    print("\nColumns:")
    print(sample.columns.tolist())

    print("\nSample records:")
    display(sample.head(3))


# Original notebook index 35; execution_count=39
required_columns = {
    "cb_objects.csv": [
        "id",
        "entity_type",
        "permalink",
        "name",
        "status",
        "founded_at",
        "closed_at"
    ],

    "cb_ipos.csv": [
        "object_id",
        "public_at"
    ],

    "cb_acquisitions.csv": [
        "acquired_object_id",
        "acquired_at"
    ]
}

schema_checks = []

for filename, columns in required_columns.items():

    available = set(ntds_schemas[filename])

    for column in columns:

        schema_checks.append({
            "file": filename,
            "column": column,
            "available": column in available
        })

schema_checks_df = pd.DataFrame(schema_checks)

display(schema_checks_df)

print(
    "\nRequired columns available:",
    schema_checks_df["available"].sum(),
    "/",
    len(schema_checks_df)
)


# Original notebook index 36; execution_count=40
object_columns = [
    "id",
    "entity_type",
    "permalink",
    "name",
    "status",
    "founded_at",
    "closed_at"
]

objects_ntds = read_csv_robust(
    ntds_files["cb_objects.csv"],
    usecols=object_columns
)

print("Total objects:", len(objects_ntds))

print("\nEntity distribution:")

display(
    objects_ntds["entity_type"]
    .value_counts(dropna=False)
)

companies_ntds = objects_ntds[
    objects_ntds["entity_type"]
    .astype("string")
    .str.strip()
    .str.lower()
    .eq("company")
].copy()

companies_ntds["closure_date"] = pd.to_datetime(
    companies_ntds["closed_at"],
    errors="coerce",
    format="mixed"
)

print("\nTotal company records:", len(companies_ntds))

print("\nStatus distribution:")

display(
    companies_ntds["status"]
    .value_counts(dropna=False)
)

closed_ntds = companies_ntds[
    companies_ntds["status"]
    .astype("string")
    .str.strip()
    .str.lower()
    .eq("closed")
]

print("\nTotal closed companies:", len(closed_ntds))

print(
    "Closed companies with parseable dates:",
    closed_ntds["closure_date"].notna().sum()
)

print(
    "Closed companies without parseable dates:",
    closed_ntds["closure_date"].isna().sum()
)

print("\nClosure date examples:")

display(
    closed_ntds[
        ["permalink", "status", "closure_date"]
    ].head(10)
)


# Original notebook index 37; execution_count=41
ipos_ntds = read_csv_robust(
    ntds_files["cb_ipos.csv"]
)

ipos_ntds["ipo_date"] = pd.to_datetime(
    ipos_ntds["public_at"],
    errors="coerce",
    format="mixed"
)

print("Total IPO records:", len(ipos_ntds))

print(
    "Unique company identifiers:",
    ipos_ntds["object_id"].nunique()
)

print(
    "Parseable IPO dates:",
    ipos_ntds["ipo_date"].notna().sum()
)

print(
    "Missing or invalid IPO dates:",
    ipos_ntds["ipo_date"].isna().sum()
)

print(
    "Earliest IPO:",
    ipos_ntds["ipo_date"].min()
)

print(
    "Latest IPO:",
    ipos_ntds["ipo_date"].max()
)

display(
    ipos_ntds[
        ["object_id", "public_at", "ipo_date"]
    ].head(10)
)


# Original notebook index 38; execution_count=42
acquisitions_ntds = read_csv_robust(
    ntds_files["cb_acquisitions.csv"]
)

acquisitions_ntds["acquisition_date"] = pd.to_datetime(
    acquisitions_ntds["acquired_at"],
    errors="coerce",
    format="mixed"
)

print(
    "Total acquisition records:",
    len(acquisitions_ntds)
)

print(
    "Unique acquired companies:",
    acquisitions_ntds["acquired_object_id"].nunique()
)

print(
    "Parseable acquisition dates:",
    acquisitions_ntds["acquisition_date"].notna().sum()
)

print(
    "Missing or invalid acquisition dates:",
    acquisitions_ntds["acquisition_date"].isna().sum()
)

display(
    acquisitions_ntds[
        [
            "acquired_object_id",
            "acquired_at",
            "acquisition_date"
        ]
    ].head(10)
)


# Original notebook index 40; execution_count=43
PRIMARY_DATASET_DIR = NTDS_DIR

# Provisional historical snapshot boundary.
# Must be confirmed against dataset provenance.
SNAPSHOT_DATE = pd.Timestamp("2013-12-31")

MIN_EVENT_DATE = pd.Timestamp("1900-01-01")

AUDIT_DIR = PROJECT_DIR / "results/audit/primary_2013"

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATASET_NAME = "Crunchbase 2013 Relational Dataset"

print("Primary dataset:", DATASET_NAME)
print("Dataset directory:", PRIMARY_DATASET_DIR)
print("Provisional snapshot date:", SNAPSHOT_DATE)
print("Audit directory:", AUDIT_DIR)


# Original notebook index 41; execution_count=44
table_columns = {

    "objects": [
        "id",
        "entity_type",
        "name",
        "permalink",
        "status",
        "category_code",
        "founded_at",
        "closed_at",
        "first_funding_at",
        "last_funding_at",
        "funding_rounds",
        "funding_total_usd",
        "milestones",
        "relationships",
        "created_at",
        "updated_at"
    ],

    "funding_rounds": [
        "id",
        "funding_round_id",
        "object_id",
        "funded_at",
        "funding_round_type",
        "raised_amount_usd",
        "created_at",
        "updated_at"
    ],

    "investments": [
        "id",
        "funding_round_id",
        "funded_object_id",
        "investor_object_id",
        "created_at",
        "updated_at"
    ],

    "milestones": [
        "id",
        "object_id",
        "milestone_at",
        "milestone_code",
        "created_at",
        "updated_at"
    ],

    "relationships": [
        "id",
        "relationship_id",
        "person_object_id",
        "relationship_object_id",
        "start_at",
        "end_at",
        "is_past",
        "created_at",
        "updated_at"
    ],

    "ipos": [
        "id",
        "object_id",
        "public_at",
        "created_at",
        "updated_at"
    ],

    "acquisitions": [
        "id",
        "acquired_object_id",
        "acquiring_object_id",
        "acquired_at",
        "created_at",
        "updated_at"
    ]
}

relational_data = {}

for table_name, columns in table_columns.items():

    filename = f"cb_{table_name}.csv"

    print(f"\nLoading {filename}...")

    relational_data[table_name] = read_csv_robust(

        ntds_files[filename],

        usecols=columns

    )

    print(
        "Shape:",
        relational_data[table_name].shape
    )

print("\nAll relational tables loaded.")


# Original notebook index 42; execution_count=45
objects = relational_data["objects"]

funding_rounds = relational_data["funding_rounds"]

investments = relational_data["investments"]

milestones = relational_data["milestones"]

relationships = relational_data["relationships"]

ipos = relational_data["ipos"]

acquisitions = relational_data["acquisitions"]


companies = objects[

    objects["entity_type"]
    .astype("string")
    .str.strip()
    .str.lower()
    .eq("company")

].copy()

print("Company records:", len(companies))

assert len(companies) == 196553


# Original notebook index 43; execution_count=46
inventory = []

for name, df in relational_data.items():

    inventory.append({

        "table": name,

        "records": len(df),

        "loaded_columns": len(df.columns),

        "duplicate_rows":
            df.duplicated().sum(),

        "missing_cells":
            df.isna().sum().sum(),

        "missing_percentage":
            round(
                df.isna().sum().sum()
                / df.size * 100,
                2
            ),

        "memory_MB":
            round(
                df.memory_usage(deep=True).sum()
                / 1024**2,
                2
            )
    })

inventory_2013 = pd.DataFrame(inventory)

display(inventory_2013)

inventory_2013.to_csv(

    AUDIT_DIR / "dataset_inventory.csv",

    index=False
)


# Original notebook index 44; execution_count=47
primary_key_checks = {

    "objects": "id",

    "funding_rounds": "funding_round_id",

    "investments": "id",

    "milestones": "id",

    "relationships": "relationship_id",

    "ipos": "id",

    "acquisitions": "id"
}

key_results = []

for table_name, key in primary_key_checks.items():

    df = relational_data[table_name]

    key_results.append({

        "table": table_name,

        "primary_key": key,

        "records": len(df),

        "unique_values":
            df[key].nunique(),

        "missing_keys":
            df[key].isna().sum(),

        "duplicate_non_null_keys":
            df[key].dropna().duplicated().sum(),

        "is_unique":
            df[key].is_unique
    })

primary_key_audit = pd.DataFrame(
    key_results
)

display(primary_key_audit)

primary_key_audit.to_csv(

    AUDIT_DIR / "primary_key_audit.csv",

    index=False
)


# Original notebook index 45; execution_count=48
all_object_ids = set(
    objects["id"].dropna()
)

company_ids = set(
    companies["id"].dropna()
)

funding_round_ids = set(
    funding_rounds["funding_round_id"].dropna()
)

join_definitions = [

    (
        "funding_rounds",
        "object_id",
        all_object_ids
    ),

    (
        "milestones",
        "object_id",
        all_object_ids
    ),

    (
        "relationships",
        "relationship_object_id",
        all_object_ids
    ),

    (
        "relationships",
        "person_object_id",
        all_object_ids
    ),

    (
        "ipos",
        "object_id",
        all_object_ids
    ),

    (
        "acquisitions",
        "acquired_object_id",
        all_object_ids
    ),

    (
        "acquisitions",
        "acquiring_object_id",
        all_object_ids
    ),

    (
        "investments",
        "funded_object_id",
        all_object_ids
    ),

    (
        "investments",
        "investor_object_id",
        all_object_ids
    ),

    (
        "investments",
        "funding_round_id",
        funding_round_ids
    )
]

join_results = []

for table_name, column, valid_ids in join_definitions:

    df = relational_data[table_name]

    missing = df[column].isna()

    matched = df[column].isin(valid_ids)

    unmatched = ~missing & ~matched

    join_results.append({

        "table": table_name,

        "foreign_key": column,

        "total_records": len(df),

        "matched_records": matched.sum(),

        "unmatched_records": unmatched.sum(),

        "missing_keys": missing.sum(),

        "match_percentage":
            round(matched.mean() * 100, 2)
    })

relational_integrity = pd.DataFrame(
    join_results
)

display(relational_integrity)

relational_integrity.to_csv(

    AUDIT_DIR / "relational_integrity.csv",

    index=False
)


# Original notebook index 46; execution_count=49
coverage_definitions = [

    (
        "Funding rounds",
        funding_rounds,
        "object_id"
    ),

    (
        "Investments",
        investments,
        "funded_object_id"
    ),

    (
        "Milestones",
        milestones,
        "object_id"
    ),

    (
        "Relationships",
        relationships,
        "relationship_object_id"
    ),

    (
        "IPOs",
        ipos,
        "object_id"
    ),

    (
        "Acquisitions",
        acquisitions,
        "acquired_object_id"
    )
]

coverage_results = []

for feature_name, df, key in coverage_definitions:

    event_company_ids = (

        set(df[key].dropna())

        & company_ids
    )

    coverage_results.append({

        "event_type": feature_name,

        "total_companies": len(companies),

        "companies_with_records":
            len(event_company_ids),

        "companies_without_records":
            len(company_ids - event_company_ids),

        "coverage_percentage":
            round(
                len(event_company_ids)
                / len(company_ids) * 100,
                2
            )
    })

company_event_coverage = pd.DataFrame(
    coverage_results
)

display(company_event_coverage)

company_event_coverage.to_csv(

    AUDIT_DIR / "company_event_coverage.csv",

    index=False
)


# Original notebook index 47; execution_count=50
company_event_coverage.plot(

    x="event_type",

    y="coverage_percentage",

    kind="bar",

    figsize=(12, 5),

    legend=False

)

plt.ylabel("Company coverage (%)")

plt.xlabel("Event type")

plt.title("Historical Event Coverage")

plt.xticks(rotation=30)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.show()


# Original notebook index 48; execution_count=52
date_definitions = {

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

date_results = []

for table_name, columns in date_definitions.items():

    df = relational_data[table_name]

    for column in columns:

        raw = df[column]

        parsed = pd.to_datetime(

            raw,

            errors="coerce",

            format="mixed"

        )

        date_results.append({

            "table": table_name,

            "column": column,

            "total_records": len(df),

            "missing": raw.isna().sum(),

            "parseable": parsed.notna().sum(),

            "unparseable":
                (raw.notna() & parsed.isna()).sum(),

            "before_1900":
                parsed.lt(MIN_EVENT_DATE).sum(),

            "after_provisional_snapshot":
                parsed.dt.normalize()
                .gt(SNAPSHOT_DATE).sum(),

            "earliest": str(parsed.min()),

            "latest": str(parsed.max()),

            "completeness_percentage":
                round(parsed.notna().mean() * 100, 2)

        })

date_integrity = pd.DataFrame(
    date_results
)

display(date_integrity)

date_integrity.to_csv(

    AUDIT_DIR / "date_integrity.csv",

    index=False
)


# Original notebook index 49; execution_count=53
milestone_company = milestones[

    milestones["object_id"].isin(company_ids)

].copy()

relationship_company = relationships[

    relationships[
        "relationship_object_id"
    ].isin(company_ids)

].copy()


milestone_company["event_date"] = pd.to_datetime(

    milestone_company["milestone_at"],

    errors="coerce",

    format="mixed"

)


relationship_company["start_date"] = pd.to_datetime(

    relationship_company["start_at"],

    errors="coerce",

    format="mixed"

)


relationship_company["end_date"] = pd.to_datetime(

    relationship_company["end_at"],

    errors="coerce",

    format="mixed"

)

print("MILESTONE AUDIT")

print(
    "Total company milestones:",
    len(milestone_company)
)

print(
    "Companies represented:",
    milestone_company["object_id"].nunique()
)

print(
    "Milestones with parseable event dates:",
    milestone_company["event_date"].notna().sum()
)

print(
    "Milestones with missing or invalid dates:",
    milestone_company["event_date"].isna().sum()
)

print("\nMilestone type distribution:")

display(

    milestone_company["milestone_code"]
    .value_counts(dropna=False)

)


print("\nRELATIONSHIP AUDIT")

print(
    "Total company relationships:",
    len(relationship_company)
)

print(
    "Companies represented:",
    relationship_company[
        "relationship_object_id"
    ].nunique()
)

print(
    "Relationships with parseable start dates:",
    relationship_company["start_date"].notna().sum()
)

print(
    "Relationships with missing or invalid start dates:",
    relationship_company["start_date"].isna().sum()
)

print(
    "Relationships with parseable end dates:",
    relationship_company["end_date"].notna().sum()
)

invalid_relationship_dates = (

    relationship_company["start_date"].notna()

    & relationship_company["end_date"].notna()

    & relationship_company["end_date"].lt(
        relationship_company["start_date"]
    )
)

print(
    "Relationships ending before they started:",
    invalid_relationship_dates.sum()
)

print("\nHistorical relationship examples:")

display(

    relationship_company[
        [
            "relationship_object_id",
            "person_object_id",
            "start_date",
            "end_date",
            "created_at"
        ]
    ].head(10)

)


# Original notebook index 50; execution_count=54
def parse_valid_event_date(series):

    parsed = pd.to_datetime(

        series,

        errors="coerce",

        format="mixed"

    )

    valid = (

        parsed.ge(MIN_EVENT_DATE)

        & parsed.dt.normalize().le(SNAPSHOT_DATE)

    )

    return parsed.where(valid)


companies["closure_date"] = (

    parse_valid_event_date(
        companies["closed_at"]
    )

)


ipos["ipo_date"] = (

    parse_valid_event_date(
        ipos["public_at"]
    )

)


acquisitions["acquisition_date"] = (

    parse_valid_event_date(
        acquisitions["acquired_at"]
    )

)


ipo_lookup = (

    ipos.dropna(
        subset=["object_id", "ipo_date"]
    )

    .groupby("object_id")["ipo_date"]

    .min()

)


acquisition_lookup = (

    acquisitions.dropna(
        subset=[
            "acquired_object_id",
            "acquisition_date"
        ]
    )

    .groupby("acquired_object_id")[
        "acquisition_date"
    ]

    .min()

)


companies["ipo_date"] = (

    companies["id"].map(ipo_lookup)

)


companies["acquisition_date"] = (

    companies["id"].map(acquisition_lookup)

)


event_columns = [

    "closure_date",

    "ipo_date",

    "acquisition_date"
]


companies["recorded_event_types"] = (

    companies[event_columns]

    .notna()

    .sum(axis=1)

)


print("Total companies:", len(companies))

print(
    "Companies with closure dates:",
    companies["closure_date"].notna().sum()
)

print(
    "Companies with IPO dates:",
    companies["ipo_date"].notna().sum()
)

print(
    "Companies with acquisition dates:",
    companies["acquisition_date"].notna().sum()
)

print(
    "Companies with multiple outcome types:",
    companies["recorded_event_types"].gt(1).sum()
)

print("\nRecorded event count distribution:")

display(

    companies["recorded_event_types"]
    .value_counts()
    .sort_index()

)


# Original notebook index 51; execution_count=55
outcome_coverage = []

status_event_mapping = {

    "closed": "closure_date",

    "ipo": "ipo_date",

    "acquired": "acquisition_date"
}

for status, event_column in status_event_mapping.items():

    subset = companies[

        companies["status"].eq(status)

    ]

    total = len(subset)

    valid_dates = subset[
        event_column
    ].notna().sum()

    outcome_coverage.append({

        "status": status,

        "total_companies": total,

        "valid_outcome_dates": valid_dates,

        "missing_outcome_dates":
            total - valid_dates,

        "coverage_percentage":
            round(valid_dates / total * 100, 2)
            if total else 0

    })

outcome_coverage_df = pd.DataFrame(
    outcome_coverage
)

display(outcome_coverage_df)

outcome_coverage_df.to_csv(

    AUDIT_DIR / "outcome_coverage.csv",

    index=False
)


print("\nClosure events by snapshot status:")

display(

    pd.crosstab(

        companies["status"],

        companies["closure_date"].notna(),

        margins=True

    )

)


print("\nIPO events by snapshot status:")

display(

    pd.crosstab(

        companies["status"],

        companies["ipo_date"].notna(),

        margins=True

    )

)


print("\nAcquisition events by snapshot status:")

display(

    pd.crosstab(

        companies["status"],

        companies["acquisition_date"].notna(),

        margins=True

    )

)


# Original notebook index 52; execution_count=56
multiple_events = companies[

    companies["recorded_event_types"].gt(1)

].copy()

print(
    "Companies with multiple outcome types:",
    len(multiple_events)
)

print("\nMultiple outcomes by status:")

display(

    multiple_events["status"]
    .value_counts()

)

print("\nExamples:")

display(

    multiple_events[
        [
            "id",
            "name",
            "status",
            "closure_date",
            "ipo_date",
            "acquisition_date"
        ]
    ].head(30)

)


companies["first_success_date"] = (

    companies[
        ["ipo_date", "acquisition_date"]
    ].min(axis=1)

)


success_then_closure = (

    companies["first_success_date"].notna()

    & companies["closure_date"].notna()

    & companies["first_success_date"].lt(
        companies["closure_date"]
    )
)


closure_then_success = (

    companies["first_success_date"].notna()

    & companies["closure_date"].notna()

    & companies["closure_date"].lt(
        companies["first_success_date"]
    )
)


same_day_events = (

    companies["first_success_date"].notna()

    & companies["closure_date"].notna()

    & companies["first_success_date"].eq(
        companies["closure_date"]
    )
)


print(
    "\nSuccess followed by closure:",
    success_then_closure.sum()
)

print(
    "Closure followed by success:",
    closure_then_success.sum()
)

print(
    "Success and closure on the same date:",
    same_day_events.sum()
)


# Original notebook index 53; execution_count=57
funding_audit = funding_rounds[

    funding_rounds["object_id"].isin(
        company_ids
    )

].copy()


funding_audit["funding_date"] = (

    parse_valid_event_date(
        funding_audit["funded_at"]
    )

)


funding_audit["funding_amount"] = (

    pd.to_numeric(

        funding_audit["raised_amount_usd"],

        errors="coerce"

    )

)


valid_funding = funding_audit[

    funding_audit["funding_date"].notna()

].copy()


first_funding_lookup = (

    valid_funding

    .groupby("object_id")[
        "funding_date"
    ]

    .min()

)


companies["first_valid_funding_date"] = (

    companies["id"].map(
        first_funding_lookup
    )

)


print(
    "Total company funding records:",
    len(funding_audit)
)

print(
    "Funding records with valid dates:",
    len(valid_funding)
)

print(
    "Funding records with missing amounts:",
    funding_audit["funding_amount"].isna().sum()
)

print(
    "Funding records with negative amounts:",
    funding_audit["funding_amount"].lt(0).sum()
)

print(
    "Companies with valid funding history:",
    companies["first_valid_funding_date"]
    .notna().sum()
)

print(
    "Companies without valid funding history:",
    companies["first_valid_funding_date"]
    .isna().sum()
)

print("\nFunding availability by company status:")

display(

    pd.crosstab(

        companies["status"],

        companies["first_valid_funding_date"]
        .notna(),

        margins=True

    )

)


# Original notebook index 54; execution_count=58
temporal_cohort = companies[

    companies["status"].isin(
        ["acquired", "ipo", "closed"]
    )

].copy()


temporal_cohort["outcome_date"] = pd.NaT


for status, event_column in status_event_mapping.items():

    mask = temporal_cohort["status"].eq(status)

    temporal_cohort.loc[

        mask,

        "outcome_date"

    ] = temporal_cohort.loc[

        mask,

        event_column

    ]


temporal_cohort["label"] = (

    temporal_cohort["status"]

    .isin(["acquired", "ipo"])

    .astype(int)

)


audit_stages = []


def record_cohort_stage(stage, df):

    audit_stages.append({

        "stage": stage,

        "total": len(df),

        "success":
            df["label"].eq(1).sum(),

        "failure":
            df["label"].eq(0).sum()

    })


record_cohort_stage(

    "Resolved snapshot outcomes",

    temporal_cohort

)


temporal_cohort = temporal_cohort[

    temporal_cohort["outcome_date"].notna()

].copy()


record_cohort_stage(

    "Valid status-specific outcome date",

    temporal_cohort

)


temporal_cohort = temporal_cohort[

    temporal_cohort[
        "first_valid_funding_date"
    ].notna()

].copy()


record_cohort_stage(

    "Valid funding history",

    temporal_cohort

)


temporal_cohort = temporal_cohort[

    temporal_cohort[
        "recorded_event_types"
    ].eq(1)

].copy()


record_cohort_stage(

    "Single documented outcome type",

    temporal_cohort

)


temporal_cohort = temporal_cohort[

    temporal_cohort["outcome_date"].gt(

        temporal_cohort[
            "first_valid_funding_date"
        ]

    )

].copy()


record_cohort_stage(

    "Outcome after first funding",

    temporal_cohort

)


cohort_funnel = pd.DataFrame(audit_stages)

display(cohort_funnel)

cohort_funnel.to_csv(

    AUDIT_DIR / "cohort_funnel.csv",

    index=False
)


print(
    "\nProvisional temporal cohort:",
    len(temporal_cohort)
)


# Original notebook index 55; execution_count=59
plt.figure(figsize=(12, 6))

plt.barh(

    cohort_funnel["stage"],

    cohort_funnel["total"]

)

for index, value in enumerate(

    cohort_funnel["total"]

):

    plt.text(

        value,

        index,

        f"  {value:,}",

        va="center"

    )

plt.gca().invert_yaxis()

plt.xlabel("Number of companies")

plt.title("Temporal Cohort Eligibility Funnel")

plt.tight_layout()

plt.show()


# Original notebook index 56; execution_count=60
window_results = []

for observation_months in [3, 6, 12, 18]:

    for followup_months in [12, 24, 36, 60]:

        prediction_date = (

            temporal_cohort[
                "first_valid_funding_date"
            ]

            + pd.DateOffset(
                months=observation_months
            )

        )

        outcome_deadline = (

            prediction_date

            + pd.DateOffset(
                months=followup_months
            )

        )

        eligible_mask = (

            outcome_deadline.le(
                SNAPSHOT_DATE
            )

            & temporal_cohort[
                "outcome_date"
            ].gt(prediction_date)

            & temporal_cohort[
                "outcome_date"
            ].le(outcome_deadline)

        )

        eligible = temporal_cohort[
            eligible_mask
        ]

        success = eligible["label"].eq(1).sum()

        failure = eligible["label"].eq(0).sum()

        total = len(eligible)

        window_results.append({

            "observation_months":
                observation_months,

            "followup_months":
                followup_months,

            "eligible_companies":
                total,

            "success":
                success,

            "failure":
                failure,

            "minority_percentage":
                round(
                    min(success, failure)
                    / total * 100,
                    2
                )
                if total else 0,

            "maximum_balanced_population":
                2 * min(success, failure)

        })


window_feasibility = pd.DataFrame(
    window_results
)

display(window_feasibility)

window_feasibility.to_csv(

    AUDIT_DIR / "window_feasibility.csv",

    index=False
)


# Original notebook index 57; execution_count=61
temporal_cohort["first_funding_year"] = (

    temporal_cohort[
        "first_valid_funding_date"
    ].dt.year

)


temporal_cohort["outcome_year"] = (

    temporal_cohort["outcome_date"]
    .dt.year

)


funding_year_distribution = pd.crosstab(

    temporal_cohort["first_funding_year"],

    temporal_cohort["label"]

).reindex(columns=[0, 1], fill_value=0)


funding_year_distribution = (

    funding_year_distribution.rename(

        columns={

            0: "failure",

            1: "success"

        }

    )

)


funding_year_distribution["total"] = (

    funding_year_distribution.sum(axis=1)

)


display(funding_year_distribution)


funding_year_distribution.to_csv(

    AUDIT_DIR / "funding_year_distribution.csv"

)


print("\nOutcome year distribution:")

outcome_year_distribution = pd.crosstab(

    temporal_cohort["outcome_year"],

    temporal_cohort["label"]

).reindex(columns=[0, 1], fill_value=0)


outcome_year_distribution = (

    outcome_year_distribution.rename(

        columns={

            0: "failure",

            1: "success"

        }

    )

)


display(outcome_year_distribution)


outcome_year_distribution.to_csv(

    AUDIT_DIR / "outcome_year_distribution.csv"

)


# Original notebook index 58; execution_count=62
plot_data = funding_year_distribution.loc[

    funding_year_distribution.index >= 1995,

    ["success", "failure"]

]

plot_data.plot(

    kind="bar",

    stacked=True,

    figsize=(15, 6)

)

plt.title(

    "Resolved Startup Outcomes by First Funding Year"

)

plt.xlabel("First funding year")

plt.ylabel("Number of startups")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# Original notebook index 59; execution_count=64
import hashlib

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# Original notebook index 60; execution_count=66
audit_dataset_path = (

    AUDIT_DIR /

    "provisional_temporal_cohort.csv"

)


temporal_cohort.to_csv(

    audit_dataset_path,

    index=False

)


dataset_metadata_2013 = {

    "dataset": DATASET_NAME,

    "source": (
        "https://drive.google.com/drive/folders/"
        "1RrcUJ5EWR5tJ5WTVkW2nJENWPkk8LNVD"
    ),

    "provisional_snapshot_date":
        str(SNAPSHOT_DATE.date()),

    "total_company_records":
        int(len(companies)),

    "provisional_temporal_cohort":
        int(len(temporal_cohort)),

    "success_records":
        int(temporal_cohort["label"].eq(1).sum()),

    "failure_records":
        int(temporal_cohort["label"].eq(0).sum()),

    "random_seed": SEED,

    "files": []

}


for filename, path in ntds_files.items():

    dataset_metadata_2013["files"].append({

        "filename": filename,

        "size_bytes":
            path.stat().st_size,

        "sha256":
            calculate_sha256(path)

    })


with open(

    AUDIT_DIR / "dataset_metadata.json",

    "w"

) as file:

    json.dump(

        dataset_metadata_2013,

        file,

        indent=4

    )


print("Audit dataset saved:", audit_dataset_path)

print("\nDataset metadata:")

print(

    json.dumps(

        dataset_metadata_2013,

        indent=4

    )

)
