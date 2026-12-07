"""54 conventional baseline experiments and plots.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 97; execution_count=103
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    matthews_corrcoef
)

from sklearn.base import clone

from xgboost import XGBClassifier

import sklearn
import xgboost
import time
import warnings

print("Scikit-learn:", sklearn.__version__)
print("XGBoost:", xgboost.__version__)

BASELINE_RESULTS_DIR = (
    PROJECT_DIR / "results/baselines"
)

BASELINE_MODEL_DIR = (
    PROJECT_DIR / "models/baselines"
)

BASELINE_RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BASELINE_MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("Baseline environment ready.")


# Original notebook index 98; execution_count=104
from sklearn.utils.class_weight import (
    compute_class_weight
)

y_train_primary = processed_splits[
    "original"
]["P2"]["y_train"]

classes = np.array([0, 1])

weights = compute_class_weight(

    class_weight="balanced",

    classes=classes,

    y=y_train_primary
)

class_weights = dict(
    zip(classes, weights)
)

n_failure = int(
    (y_train_primary == 0).sum()
)

n_success = int(
    (y_train_primary == 1).sum()
)

xgb_scale_pos_weight = (
    n_failure / n_success
)

print("Training failures:", n_failure)

print("Training successes:", n_success)

print("\nBalanced class weights:")

print(class_weights)

print(
    "\nXGBoost scale_pos_weight:",
    xgb_scale_pos_weight
)

print(
    "\nRelative failure-to-success weight:",
    class_weights[0] / class_weights[1]
)


# Original notebook index 99; execution_count=105
baseline_models = {

    "B0_Majority": DummyClassifier(

        strategy="most_frequent"
    ),

    "B1_LogisticRegression": LogisticRegression(

        C=1.0,

        max_iter=2000,

        random_state=SEED
    ),

    "B2_WeightedLogisticRegression": LogisticRegression(

        C=1.0,

        class_weight="balanced",

        max_iter=2000,

        random_state=SEED
    ),

    "B3_KNN": KNeighborsClassifier(

        n_neighbors=5,

        weights="uniform",

        metric="euclidean"
    ),

    "B4_WeightedKNN": KNeighborsClassifier(

        n_neighbors=5,

        weights="distance",

        metric="euclidean"
    ),

    "B5_RandomForest": RandomForestClassifier(

        n_estimators=200,

        max_depth=5,

        min_samples_leaf=5,

        random_state=SEED,

        n_jobs=-1
    ),

    "B6_WeightedRandomForest": RandomForestClassifier(

        n_estimators=200,

        max_depth=5,

        min_samples_leaf=5,

        class_weight="balanced",

        random_state=SEED,

        n_jobs=-1
    ),

    "B7_XGBoost": XGBClassifier(

        n_estimators=100,

        max_depth=3,

        learning_rate=0.05,

        subsample=0.8,

        colsample_bytree=0.8,

        reg_lambda=1.0,

        objective="binary:logistic",

        eval_metric="logloss",

        tree_method="hist",

        random_state=SEED,

        n_jobs=2
    ),

    "B8_WeightedXGBoost": XGBClassifier(

        n_estimators=100,

        max_depth=3,

        learning_rate=0.05,

        subsample=0.8,

        colsample_bytree=0.8,

        reg_lambda=1.0,

        scale_pos_weight=xgb_scale_pos_weight,

        objective="binary:logistic",

        eval_metric="logloss",

        tree_method="hist",

        random_state=SEED,

        n_jobs=2
    )
}

print(
    "Number of baseline models:",
    len(baseline_models)
)

for name in baseline_models:

    print(name)


# Original notebook index 100; execution_count=106
def evaluate_predictions(

    y_true,

    y_pred,

    y_probability=None

):

    y_true = np.asarray(y_true)

    y_pred = np.asarray(y_pred)

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        y_pred,

        labels=[0, 1]

    ).ravel()

    result = {

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "macro_precision": precision_score(

            y_true,

            y_pred,

            average="macro",

            zero_division=0
        ),

        "macro_recall": recall_score(

            y_true,

            y_pred,

            average="macro",

            zero_division=0
        ),

        "macro_f1": f1_score(

            y_true,

            y_pred,

            average="macro",

            zero_division=0
        ),

        "weighted_f1": f1_score(

            y_true,

            y_pred,

            average="weighted",

            zero_division=0
        ),

        "failure_precision": precision_score(

            y_true,

            y_pred,

            pos_label=0,

            zero_division=0
        ),

        "failure_recall": recall_score(

            y_true,

            y_pred,

            pos_label=0,

            zero_division=0
        ),

        "failure_f1": f1_score(

            y_true,

            y_pred,

            pos_label=0,

            zero_division=0
        ),

        "success_precision": precision_score(

            y_true,

            y_pred,

            pos_label=1,

            zero_division=0
        ),

        "success_recall": recall_score(

            y_true,

            y_pred,

            pos_label=1,

            zero_division=0
        ),

        "success_f1": f1_score(

            y_true,

            y_pred,

            pos_label=1,

            zero_division=0
        ),

        "mcc": matthews_corrcoef(
            y_true, y_pred
        ),

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn),

        "true_positive": int(tp)
    }

    if y_probability is not None:

        y_probability = np.asarray(
            y_probability
        )

        result["roc_auc"] = roc_auc_score(

            y_true,

            y_probability
        )

        result["success_average_precision"] = (
            average_precision_score(

                y_true,

                y_probability
            )
        )

        result["failure_average_precision"] = (
            average_precision_score(

                1 - y_true,

                1 - y_probability
            )
        )

    else:

        result["roc_auc"] = np.nan

        result["success_average_precision"] = np.nan

        result["failure_average_precision"] = np.nan

    return result


print("Evaluation function initialized.")


# Original notebook index 101; execution_count=107
primary_data = processed_splits[
    "original"
]["P2"]

majority_model = DummyClassifier(

    strategy="most_frequent"
)

majority_model.fit(

    primary_data["X_train"],

    primary_data["y_train"]
)

majority_predictions = majority_model.predict(

    primary_data["X_test"]
)

majority_probabilities = majority_model.predict_proba(

    primary_data["X_test"]

)[:, 1]

majority_metrics = evaluate_predictions(

    primary_data["y_test"],

    majority_predictions,

    majority_probabilities
)

display(

    pd.DataFrame(

        [majority_metrics]

    ).round(4).T
)

print("\nClassification report:\n")

print(

    classification_report(

        primary_data["y_test"],

        majority_predictions,

        labels=[0, 1],

        target_names=["Failure", "Success"],

        zero_division=0
    )
)


# Original notebook index 102; execution_count=108
baseline_results = []

baseline_predictions = []

trained_baselines = {}

total_experiments = (

    len(processed_splits)

    * 3

    * len(baseline_models)
)

experiment_number = 0

experiment_start = time.perf_counter()

for feature_name, configurations in processed_splits.items():

    for preprocessing_name, data in configurations.items():

        X_train = data["X_train"]

        X_test = data["X_test"]

        y_train = data["y_train"]

        y_test = data["y_test"]

        for model_name, estimator in baseline_models.items():

            experiment_number += 1

            print(
                f"[{experiment_number}/{total_experiments}] "
                f"{feature_name} | "
                f"{preprocessing_name} | "
                f"{model_name}"
            )

            model = clone(estimator)

            start_train = time.perf_counter()

            model.fit(
                X_train,
                y_train
            )

            training_time = (

                time.perf_counter()

                - start_train
            )

            start_inference = time.perf_counter()

            y_pred = model.predict(
                X_test
            )

            y_prob = model.predict_proba(
                X_test
            )[:, 1]

            inference_time = (

                time.perf_counter()

                - start_inference
            )

            metrics = evaluate_predictions(

                y_test,

                y_pred,

                y_prob
            )

            metrics.update({

                "feature_set": feature_name,

                "preprocessing": preprocessing_name,

                "model": model_name,

                "training_records": len(y_train),

                "testing_records": len(y_test),

                "training_time_seconds": training_time,

                "inference_time_seconds": inference_time
            })

            baseline_results.append(metrics)

            prediction_df = data[
                "test_metadata"
            ][
                [
                    "company_id",
                    "prediction_date",
                    "label"
                ]
            ].copy()

            prediction_df["feature_set"] = (
                feature_name
            )

            prediction_df["preprocessing"] = (
                preprocessing_name
            )

            prediction_df["model"] = (
                model_name
            )

            prediction_df["prediction"] = (
                y_pred
            )

            prediction_df["success_probability"] = (
                y_prob
            )

            baseline_predictions.append(
                prediction_df
            )

            model_key = (

                feature_name,

                preprocessing_name,

                model_name
            )

            trained_baselines[model_key] = model

            model_directory = (

                BASELINE_MODEL_DIR

                / feature_name

                / preprocessing_name
            )

            model_directory.mkdir(

                parents=True,

                exist_ok=True
            )

            joblib.dump(

                model,

                model_directory /

                f"{model_name}.joblib"
            )

            print(

                f"    Accuracy: "
                f"{metrics['accuracy']:.4f} | "

                f"Macro-F1: "
                f"{metrics['macro_f1']:.4f} | "

                f"Failure recall: "
                f"{metrics['failure_recall']:.4f}"
            )

baseline_results_df = pd.DataFrame(
    baseline_results
)

baseline_predictions_df = pd.concat(

    baseline_predictions,

    ignore_index=True
)

print("\n" + "=" * 70)

print("ALL BASELINE EXPERIMENTS COMPLETED")

print("=" * 70)

print(
    "Experiments:",
    len(baseline_results_df)
)

print(
    "Individual predictions:",
    len(baseline_predictions_df)
)

print(

    "Total elapsed seconds:",

    round(

        time.perf_counter() - experiment_start,

        2
    )
)


# Original notebook index 103; execution_count=109
comparison_columns = [

    "model",

    "accuracy",

    "balanced_accuracy",

    "macro_f1",

    "failure_recall",

    "success_recall",

    "roc_auc",

    "mcc"
]

primary_baseline_results = baseline_results_df[

    baseline_results_df["feature_set"].eq(
        "original"
    )

    & baseline_results_df["preprocessing"].eq(
        "P2"
    )

].copy()

display(

    primary_baseline_results[

        comparison_columns

    ].sort_values(

        "macro_f1",

        ascending=False

    ).round(4)
)

primary_baseline_results.to_csv(

    BASELINE_RESULTS_DIR /

    "primary_baseline_results.csv",

    index=False
)


# Original notebook index 104; execution_count=110
feature_comparison = baseline_results_df[

    baseline_results_df["preprocessing"].eq(
        "P2"
    )

].pivot(

    index="model",

    columns="feature_set",

    values="macro_f1"
)

feature_comparison["funding_minus_original"] = (

    feature_comparison["funding"]

    - feature_comparison["original"]
)

display(

    feature_comparison.round(4)
)

feature_comparison.to_csv(

    BASELINE_RESULTS_DIR /

    "feature_configuration_comparison.csv"
)


# Original notebook index 105; execution_count=111
preprocessing_comparison = (

    baseline_results_df.pivot(

        index=[
            "feature_set",
            "model"
        ],

        columns="preprocessing",

        values="macro_f1"
    )
)

display(

    preprocessing_comparison.round(4)
)

preprocessing_comparison.to_csv(

    BASELINE_RESULTS_DIR /

    "preprocessing_comparison.csv"
)


# Original notebook index 106; execution_count=112
plot_results = primary_baseline_results.sort_values(

    "macro_f1",

    ascending=True
)

plt.figure(figsize=(12, 7))

plt.barh(

    plot_results["model"],

    plot_results["macro_f1"],

    color="steelblue"
)

for index, score in enumerate(

    plot_results["macro_f1"]

):

    plt.text(

        score + 0.01,

        index,

        f"{score:.3f}",

        va="center"
    )

plt.xlabel("Macro-F1")

plt.ylabel("Baseline model")

plt.title(

    "Machine Learning Baselines — Original Features / P2"
)

plt.xlim(0, 1.1)

plt.grid(
    axis="x",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(

    BASELINE_RESULTS_DIR /

    "primary_baseline_macro_f1.png",

    dpi=300,

    bbox_inches="tight"
)

plt.show()


# Original notebook index 107; execution_count=113
recall_comparison = (

    primary_baseline_results

    .set_index("model")[

        [
            "failure_recall",
            "success_recall"
        ]
    ]
)

recall_comparison.plot(

    kind="bar",

    figsize=(14, 6),

    color=[
        "indianred",
        "seagreen"
    ]
)

plt.ylabel("Recall")

plt.xlabel("Baseline model")

plt.title(

    "Class-Specific Recall — Original Features / P2"
)

plt.ylim(0, 1.1)

plt.xticks(rotation=35, ha="right")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(

    BASELINE_RESULTS_DIR /

    "class_recall_comparison.png",

    dpi=300,

    bbox_inches="tight"
)

plt.show()


# Original notebook index 108; execution_count=114
fig, axes = plt.subplots(

    3,

    3,

    figsize=(15, 13)
)

axes = axes.flatten()

for index, model_name in enumerate(

    baseline_models.keys()

):

    subset = baseline_predictions_df[

        baseline_predictions_df[
            "feature_set"
        ].eq("original")

        & baseline_predictions_df[
            "preprocessing"
        ].eq("P2")

        & baseline_predictions_df[
            "model"
        ].eq(model_name)
    ]

    cm = confusion_matrix(

        subset["label"],

        subset["prediction"],

        labels=[0, 1]
    )

    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        cmap="Blues",

        cbar=False,

        xticklabels=[
            "Failure",
            "Success"
        ],

        yticklabels=[
            "Failure",
            "Success"
        ],

        ax=axes[index]
    )

    axes[index].set_title(

        model_name.replace("_", " "),

        fontsize=10
    )

    axes[index].set_xlabel(
        "Predicted"
    )

    axes[index].set_ylabel(
        "Actual"
    )

plt.suptitle(

    "Confusion Matrices — Original Features / P2",

    fontsize=16
)

plt.tight_layout()

plt.savefig(

    BASELINE_RESULTS_DIR /

    "baseline_confusion_matrices.png",

    dpi=300,

    bbox_inches="tight"
)

plt.show()


# Original notebook index 109; execution_count=115
baseline_results_df.to_csv(

    BASELINE_RESULTS_DIR /

    "all_baseline_results.csv",

    index=False
)

baseline_predictions_df.to_csv(

    BASELINE_RESULTS_DIR /

    "all_baseline_predictions.csv",

    index=False
)

baseline_metadata = {

    "total_experiments":
        int(len(baseline_results_df)),

    "total_predictions":
        int(len(baseline_predictions_df)),

    "training_records":
        int(len(primary_data["y_train"])),

    "testing_records":
        int(len(primary_data["y_test"])),

    "primary_feature_set":
        "original",

    "primary_preprocessing":
        "P2",

    "primary_metric":
        "macro_f1",

    "hyperparameter_strategy":
        "prespecified_no_test_tuning",

    "sklearn_version":
        sklearn.__version__,

    "xgboost_version":
        xgboost.__version__,

    "random_seed":
        SEED,

    "model_parameters": {

        name: model.get_params()

        for name, model in baseline_models.items()
    }
}

with open(

    BASELINE_RESULTS_DIR /

    "baseline_metadata.json",

    "w"

) as file:

    json.dump(

        baseline_metadata,

        file,

        indent=4,

        default=str
    )

print("All baseline results saved.")

print("\nGenerated files:\n")

for path in sorted(

    BASELINE_RESULTS_DIR.iterdir()

):

    if path.is_file():

        print(

            f"{path.name:<45}"

            f"{path.stat().st_size / 1024:.2f} KB"
        )
