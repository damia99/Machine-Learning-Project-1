
import numpy as np



def confusion_counts(y_true, y_pred):

    label_map = {
        "Spam": 1,
        "Ham": 0,
        1: 1,
        0: 0
    }

    y_true = np.array([label_map[x] for x in y_true])
    y_pred = np.array([label_map[x] for x in y_pred])

    if y_true.shape != y_pred.shape:
        raise ValueError("Labels must have the same shape.")

    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    return TP, TN, FP, FN


def weighted_accuracy(TP, TN, FP, FN, lam):
    numerator = lam * TN + TP
    denominator = lam * (TN + FP) + TP + FN

    if denominator == 0:
        return None

    return numerator / denominator


def spam_precision(TP, FP):
    if TP + FP == 0:
        return None

    return TP / (TP + FP)


def spam_recall(TP, FN):
    if TP + FN == 0:
        return None

    return TP / (TP + FN)


def total_cost_ratio(TP, FP, FN, lam):
    numerator = TP + FN
    denominator = lam * FP + FN

    if denominator == 0:
        if numerator > 0:
            return float("inf")
        return None

    return numerator / denominator


def evaluate_metrics(TP, TN, FP, FN, lam):
    return {
        "Lambda": lam,
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "Weighted Accuracy": weighted_accuracy(
            TP, TN, FP, FN, lam
        ),
        "Precision": spam_precision(TP, FP),
        "Recall": spam_recall(TP, FN),
        "TCR": total_cost_ratio(TP, FP, FN, lam)
    }


def micro_evaluate(fold_results, lam):
    TP = sum(fold[0] for fold in fold_results)
    TN = sum(fold[1] for fold in fold_results)
    FP = sum(fold[2] for fold in fold_results)
    FN = sum(fold[3] for fold in fold_results)

    return evaluate_metrics(TP, TN, FP, FN, lam)
