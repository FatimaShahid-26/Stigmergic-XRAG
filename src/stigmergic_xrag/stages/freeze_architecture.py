"""Frozen exploratory architecture and paired evaluation plan.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 284; execution_count=99
REVISED_ARCHITECTURE_CONFIG = {
    "architecture": "Stigmergic_XRAG_Revised_V1",

    "historical_eligibility": "observed_outcome_date",

    "feature_set": "original",

    "preprocessing": "P2",

    "candidate_k": 50,

    "context_k": 10,

    "retrieval_configuration": "R1_P1",

    "retrieval_predictive_weight": 0.25,

    "selection_predictive_weight": 0.25,

    "feature_importance_model": {
        "model": "LogisticRegression",
        "class_weight": "balanced",
        "C": 1.0,
        "uniform_weight": 0.20
    },

    "fitness_weights": ORIGINAL_FITNESS_WEIGHTS.copy(),

    "aco_configuration": FROZEN_SEARCH_CONFIG.copy(),

    "local_search": False,

    "llm_model": "gemini-3.5-flash-lite",

    "temperature": 0.0,

    "max_tokens": 2048,

    "primary_metric": "macro_f1",

    "random_seed": 42,

    "development_companies": 193,

    "evaluation_status": "exploratory"
}

with open(
    DEVELOPMENT_DIR / "revised_architecture_config.json",
    "w"
) as file:

    json.dump(
        REVISED_ARCHITECTURE_CONFIG,
        file,
        indent=4
    )

print(json.dumps(
    REVISED_ARCHITECTURE_CONFIG,
    indent=4
))

print("\nPASS: Revised architecture frozen.")


# Original notebook index 285; execution_count=100
architecture_comparison = pd.DataFrame([

    {
        "component": "Historical eligibility",
        "original": "Full outcome maturity",
        "revised": "Observed outcome date"
    },

    {
        "component": "Historical population",
        "original": "239",
        "revised": "630"
    },

    {
        "component": "Candidate retrieval",
        "original": "Euclidean",
        "revised": "75% Euclidean + 25% predictive"
    },

    {
        "component": "Selection relevance",
        "original": "Euclidean",
        "revised": "75% Euclidean + 25% predictive"
    },

    {
        "component": "Candidate count",
        "original": "50",
        "revised": "50"
    },

    {
        "component": "Context size",
        "original": "10",
        "revised": "10"
    },

    {
        "component": "Ants",
        "original": "15",
        "revised": "30"
    },

    {
        "component": "Iterations",
        "original": "20",
        "revised": "50"
    },

    {
        "component": "Alpha",
        "original": "1.0",
        "revised": "4.0"
    },

    {
        "component": "Beta",
        "original": "2.0",
        "revised": "10.0"
    },

    {
        "component": "Evaporation",
        "original": "0.20",
        "revised": "0.20"
    },

    {
        "component": "Fitness weights",
        "original": "0.40 / 0.20 / 0.15 / 0.25",
        "revised": "Unchanged"
    },

    {
        "component": "LLM",
        "original": "Gemini 3.5 Flash-Lite",
        "revised": "Unchanged"
    }
])

display(architecture_comparison)

architecture_comparison.to_csv(
    DEVELOPMENT_DIR /
    "original_vs_revised_architecture.csv",
    index=False
)

print("PASS: Methodological changes documented.")


# Original notebook index 286; execution_count=101
REVISED_LLM_METHODS = [

    "ZeroShot",

    "Original_Top10",

    "Original_ACO",

    "Expanded_Top10",

    "Expanded_Original_ACO",

    "Tuned_ACO",

    "Revised_Greedy",

    "Revised_ACO_NoPheromone",

    "Revised_ACO"
]

REUSED_METHODS = [
    "ZeroShot",
    "Original_Top10",
    "Original_ACO"
]

NEW_METHODS = [
    method
    for method in REVISED_LLM_METHODS
    if method not in REUSED_METHODS
]

REVISED_EVALUATION_IDS = sorted(
    complete_query_ids
)

assert len(REVISED_EVALUATION_IDS) == 58

revised_evaluation_plan = {
    "evaluation_companies": len(
        REVISED_EVALUATION_IDS
    ),

    "total_methods": len(
        REVISED_LLM_METHODS
    ),

    "reused_methods": REUSED_METHODS,

    "new_methods": NEW_METHODS,

    "total_predictions": (
        len(REVISED_EVALUATION_IDS)
        * len(REVISED_LLM_METHODS)
    ),

    "new_api_requests": (
        len(REVISED_EVALUATION_IDS)
        * len(NEW_METHODS)
    ),

    "query_ids": REVISED_EVALUATION_IDS,

    "evaluation_type": "exploratory_paired_comparison"
}

display(pd.DataFrame({
    "method": REVISED_LLM_METHODS,
    "requires_new_inference": [
        method in NEW_METHODS
        for method in REVISED_LLM_METHODS
    ]
}))

print(json.dumps(
    {
        key: value
        for key, value
        in revised_evaluation_plan.items()
        if key != "query_ids"
    },
    indent=4
))

with open(
    DEVELOPMENT_DIR /
    "revised_llm_evaluation_plan.json",
    "w"
) as file:

    json.dump(
        revised_evaluation_plan,
        file,
        indent=4
    )

print("\nPASS: Revised evaluation plan established.")
