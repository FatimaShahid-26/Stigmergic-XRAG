"""Recovered metric function used for development and final evaluation (distinct from initial ML version).

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 194; execution_count=14
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

def evaluate_predictions(
    y_true,
    y_pred,
    y_probability=None
):

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    results = {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "macro_precision": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "failure_precision": precision_score(
            y_true, y_pred,
            pos_label=0,
            zero_division=0
        ),

        "failure_recall": recall_score(
            y_true, y_pred,
            pos_label=0,
            zero_division=0
        ),

        "failure_f1": f1_score(
            y_true, y_pred,
            pos_label=0,
            zero_division=0
        ),

        "success_precision": precision_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "success_recall": recall_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "success_f1": f1_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "mcc": matthews_corrcoef(
            y_true, y_pred
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "roc_auc": np.nan,
        "average_precision": np.nan
    }

    if y_probability is not None:

        y_probability = np.asarray(
            y_probability,
            dtype=float
        )

        if len(np.unique(y_true)) == 2:

            results["roc_auc"] = roc_auc_score(
                y_true,
                y_probability
            )

            results["average_precision"] = (
                average_precision_score(
                    y_true,
                    y_probability
                )
            )

    return results
