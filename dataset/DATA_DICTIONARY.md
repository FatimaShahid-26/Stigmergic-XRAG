# Stigmergic-XRAG — Dataset Data Dictionary

## Dataset overview

- Source: Crunchbase 2013 historical startup dataset
- Historical inference population: 630 companies
- Successful outcomes: 474
- Failed outcomes: 156
- Total columns: 16
- Predictive features: 8
- Evaluation cutoff: January 1, 2010
- Dataset snapshot boundary: December 12, 2013
- Prediction horizon: 36 months

## Predictive features

| Feature | Type | Description |
|---|---|---|
| total_funding | Float | Total recorded funding in USD |
| funding_rounds | Integer | Number of recorded funding rounds |
| company_age | Float | Company age in years at prediction cutoff |
| funding_velocity | Float | Funding amount per year of company age |
| milestones | Integer | Number of recorded milestones |
| milestone_velocity | Float | Milestones per year of company age |
| relationships | Integer | Number of recorded relationships |
| relationship_density | Float | Distinct associated people per year of company age |

## Metadata and evidence quality

| Column | Description |
|---|---|
| company_id | Historical company identifier |
| prediction_date | Temporal prediction cutoff |
| outcome_date | Date of documented company outcome |
| outcome_deadline | End of the outcome observation horizon |
| label | Binary outcome: 1 for success and 0 for failure |
| funding_amount_coverage | Proportion of funding amount information available |
| valid_age_indicator | Binary indicator of valid company age |
| evidence_quality | Combined funding coverage and age validity measure |

Success represents a documented acquisition or IPO, while failure represents a documented closure, according to the research cohort definitions.

## Preprocessing

The P2 preprocessing configuration applies:

1. Logarithmic transformation using log1p.
2. Median imputation for missing feature values.
3. Min-max feature scaling.

Preprocessing parameters are fitted using the historical population.

## Research reproducibility

The prediction engine retrieves 50 historical candidates and applies Ant Colony Optimization to select 10 historical peers.

The generated inference artifacts are verified using SHA-256 checksums recorded in the artifact manifest.

The dataset represents historical research evidence and is not a continuously updated commercial startup database.

## Data governance

Original data and derived records must be reviewed for redistribution permissions before publication. Private deployment artifacts and generated prediction caches are excluded from Git version control.