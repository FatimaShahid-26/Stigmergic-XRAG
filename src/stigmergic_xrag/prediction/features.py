
from dataclasses import dataclass, asdict
from datetime import date
from typing import Optional
from numbers import Real

import math
import numpy as np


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

MINIMUM_PREDICTION_DATE = date(2010, 1, 1)
DATASET_SNAPSHOT_DATE = date(2013, 12, 12)


class InputValidationError(ValueError):
    """Invalid startup input."""


# ============================================================
# Input and output structures
# ============================================================

@dataclass(frozen=True)
class StartupInput:

    total_funding: Optional[float]
    funding_rounds: int
    company_age: Optional[float]

    milestones: int
    relationships: int
    distinct_people: int

    funding_amount_coverage: float
    prediction_date: str


@dataclass
class StartupFeatures:

    total_funding: Optional[float]
    funding_rounds: int
    company_age: Optional[float]
    funding_velocity: Optional[float]

    milestones: int
    milestone_velocity: Optional[float]

    relationships: int
    relationship_density: Optional[float]

    funding_amount_coverage: float
    valid_age_indicator: int
    evidence_quality: float

    prediction_date: str
    warnings: list[str]

    def to_dict(self):

        return asdict(self)

    def raw_feature_dict(self):

        return {
            name: getattr(self, name)
            for name in ORIGINAL_FEATURES
        }

    def to_numpy(self):

        values = [
            (
                np.nan
                if getattr(self, name) is None
                else getattr(self, name)
            )
            for name in ORIGINAL_FEATURES
        ]

        return np.array(
            values,
            dtype=np.float64
        ).reshape(1, -1)


# ============================================================
# Validation utilities
# ============================================================

def validate_number(
    name,
    value,
    minimum=0,
    maximum=None,
    allow_missing=False
):

    if value is None:

        if allow_missing:
            return None

        raise InputValidationError(
            f"{name} is required."
        )

    if isinstance(value, bool) or not isinstance(
        value, Real
    ):

        raise InputValidationError(
            f"{name} must be numeric."
        )

    try:
        value = float(value)

    except (OverflowError, ValueError):

        raise InputValidationError(
            f"{name} is outside the supported numeric range."
        )

    if not math.isfinite(value):

        raise InputValidationError(
            f"{name} must be finite."
        )

    if value < minimum:

        raise InputValidationError(
            f"{name} must be at least {minimum}."
        )

    if maximum is not None and value > maximum:

        raise InputValidationError(
            f"{name} must not exceed {maximum}."
        )

    return value


def validate_count(name, value):

    value = validate_number(name, value)

    if not value.is_integer():

        raise InputValidationError(
            f"{name} must be a whole number."
        )

    return int(value)


def validate_prediction_date(value):

    try:

        prediction_date = date.fromisoformat(value)

    except (ValueError, TypeError):

        raise InputValidationError(
            "Prediction date must use YYYY-MM-DD format."
        )

    if prediction_date < MINIMUM_PREDICTION_DATE:

        raise InputValidationError(
            "Prediction date must be on or after "
            "2010-01-01 for this frozen configuration."
        )

    if prediction_date > date.today():

        raise InputValidationError(
            "Prediction date cannot be in the future."
        )

    return prediction_date


def safe_divide(numerator, denominator):

    if numerator is None or denominator is None:

        return None

    if denominator <= 0:

        return None

    result = float(numerator) / float(denominator)

    if not math.isfinite(result):

        raise InputValidationError(
            "A derived feature exceeds the supported "
            "numeric range."
        )

    return result


# ============================================================
# Feature engineering
# ============================================================

def build_startup_features(
    startup: StartupInput
) -> StartupFeatures:

    warnings = []

    total_funding = validate_number(
        "Total funding",
        startup.total_funding,
        allow_missing=True
    )

    funding_rounds = validate_count(
        "Funding rounds",
        startup.funding_rounds
    )

    company_age = validate_number(
        "Company age",
        startup.company_age,
        allow_missing=True
    )

    milestones = validate_count(
        "Milestones",
        startup.milestones
    )

    relationships = validate_count(
        "Relationships",
        startup.relationships
    )

    distinct_people = validate_count(
        "Distinct associated people",
        startup.distinct_people
    )

    coverage = validate_number(
        "Funding amount coverage",
        startup.funding_amount_coverage,
        minimum=0,
        maximum=1
    )

    prediction_date = validate_prediction_date(
        startup.prediction_date
    )

    # --------------------------------------------------------
    # Cross-field validation
    # --------------------------------------------------------

    if funding_rounds < 1:

        raise InputValidationError(
            "At least one recorded funding round is required "
            "to match the research population."
        )

    if distinct_people > relationships:

        raise InputValidationError(
            "Distinct associated people cannot exceed "
            "the number of relationship records."
        )

    if total_funding is None and coverage > 0:

        raise InputValidationError(
            "Funding coverage must be zero when all "
            "funding amounts are unknown."
        )

    if total_funding is not None and coverage == 0:

        raise InputValidationError(
            "Known funding requires positive "
            "funding amount coverage."
        )

    # --------------------------------------------------------
    # Missingness and age validity
    # --------------------------------------------------------

    if company_age is None or company_age == 0:

        company_age = None

        valid_age_indicator = 0

        warnings.append(
            "Company age is unavailable or invalid. "
            "Age-dependent features remain unknown."
        )

    else:

        valid_age_indicator = 1

    if total_funding is None:

        warnings.append(
            "Total funding is unknown, not zero."
        )

    elif coverage < 1:

        warnings.append(
            "Funding information is incomplete. "
            "Total funding represents known amounts only."
        )

    if milestones == 0:

        warnings.append(
            "Zero milestones means no recorded milestones, "
            "not necessarily no real-world activity."
        )

    if relationships == 0:

        warnings.append(
            "Zero relationships means no recorded "
            "relationships."
        )

    if prediction_date.year != 2010:

        warnings.append(
            "The requested prediction date is outside "
            "the original temporal evaluation year."
        )

    if prediction_date > DATASET_SNAPSHOT_DATE:

        warnings.append(
            "Prediction date is later than the historical "
            "dataset snapshot. Contemporary predictive "
            "performance has not been validated."
        )

    # --------------------------------------------------------
    # Derived features
    # --------------------------------------------------------

    funding_velocity = safe_divide(
        total_funding,
        company_age
    )

    milestone_velocity = safe_divide(
        milestones,
        company_age
    )

    relationship_density = safe_divide(
        distinct_people,
        company_age
    )

    evidence_quality = (
        coverage + valid_age_indicator
    ) / 2.0

    return StartupFeatures(

        total_funding=total_funding,

        funding_rounds=funding_rounds,

        company_age=company_age,

        funding_velocity=funding_velocity,

        milestones=milestones,

        milestone_velocity=milestone_velocity,

        relationships=relationships,

        relationship_density=relationship_density,

        funding_amount_coverage=coverage,

        valid_age_indicator=valid_age_indicator,

        evidence_quality=evidence_quality,

        prediction_date=prediction_date.isoformat(),

        warnings=warnings
    )
