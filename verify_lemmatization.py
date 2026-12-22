"""Reproduce Table 4 and independently validate the experiment CSVs.

Run from the project folder after run_experiments.py. No model-selection or
test-fold information is used to fit the classifier. The paired t-tests are
exploratory: the cross-validation training sets overlap.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from experiment_utils import prepare_data, LAMBDAS, VERSIONS
from feature_selection import rank_mi, select_features
from metrics import confusion_counts
from naive_bayes import MultinomialNB
from preprocessing import DATASET_PATH, get_version_data


ROOT = Path(__file__).resolve().parent
KEYS = ["Corpus", "Vocabulary Size", "Training Percentage", "Lambda"]
COUNTS = ["TP", "TN", "FP", "FN"]
MEASURES = ["Weighted Accuracy", "Precision", "Recall", "TCR"]
CONTRASTS = [("bare", "lemm"), ("stop", "lemm_stop")]


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, returned in the original order."""
    p = np.asarray(p_values, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("All p-values must be finite and between 0 and 1")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def calculate_metrics(counts, lam):
    """Independent implementation for checking the saved metrics."""
    tp, tn, fp, fn = map(int, counts)
    cost = lam * fp + fn
    return {
        "Weighted Accuracy": (lam * tn + tp) / (lam * (tn + fp) + tp + fn),
        "Precision": tp / (tp + fp) if tp + fp else np.nan,
        "Recall": tp / (tp + fn) if tp + fn else np.nan,
        "TCR": (tp + fn) / cost if cost else (np.inf if tp + fn else np.nan),
    }


def fold_metrics(documents, matrices, vocabulary_size):
    rows = []
    # Ensure paired observations correspond to the same messages and fold.
    reference = sorted((d["fold"], d["filename"], d["label"])
                       for d in documents if d["version"] == "bare")
    assert len(reference) == 2893
    for version in VERSIONS:
        keys = sorted((d["fold"], d["filename"], d["label"])
                      for d in documents if d["version"] == version)
        assert keys == reference, f"Unmatched corpus messages: {version}"
        X, y, folds = get_version_data(documents, matrices, version)
        assert set(folds) == set(range(1, 11))
        assert (y == "Spam").sum() == 481 and (y == "Ham").sum() == 2412
        for fold in range(1, 11):
            train, test = folds != fold, folds == fold
            ranked, _ = rank_mi(X[train], y[train])
            selected = select_features(ranked, vocabulary_size)
            assert len(selected) > 0
            model = MultinomialNB(alpha=1.0)
            model.fit(X[train][:, selected], (y[train] == "Spam").astype(int))
            for lam in LAMBDAS:
                prediction = model.predict(X[test][:, selected], lam=lam)
                counts = confusion_counts((y[test] == "Spam").astype(int), prediction)
                assert sum(counts) == test.sum()
                rows.append({"Corpus": version, "Fold": fold, "Lambda": lam,
                             **dict(zip(COUNTS, counts)), **calculate_metrics(counts, lam)})
        print(f"Paired-fold data prepared: {version}", flush=True)
    return pd.DataFrame(rows)


def paired_tests(folds):
    rows = []
    for before, after in CONTRASTS:
        for lam in LAMBDAS:
            a = folds[(folds.Corpus == before) & (folds.Lambda == lam)].set_index("Fold").sort_index()
            b = folds[(folds.Corpus == after) & (folds.Lambda == lam)].set_index("Fold").sort_index()
            assert list(a.index) == list(b.index) == list(range(1, 11))
            x, y = a["Weighted Accuracy"].to_numpy(), b["Weighted Accuracy"].to_numpy()
            p = 1.0 if np.array_equal(x, y) else float(ttest_rel(y, x).pvalue)
            rows.append({"Comparison": f"{before} -> {after}", "Lambda": lam,
                         "Delta Wacc (pp)": 100 * np.mean(y - x), "p-value": p})
    result = pd.DataFrame(rows)
    result["Adjusted p"] = holm_adjust(result["p-value"])
    result["Significant at 0.05"] = result["Adjusted p"] < 0.05
    return result


def validate_saved(results_dir, folds):
    """Recalculate each pooled metric and verify fold sums and baseline joins."""
    frames = []
    for exp, expected in ((1, 18), (2, 12), (3, 30)):
        frame = pd.read_csv(results_dir / f"experiment{exp}.csv", dtype={"Vocabulary Size": str})
        assert len(frame) == expected and not frame.duplicated(KEYS).any()
        assert (frame.TP + frame.FN == 481).all() and (frame.TN + frame.FP == 2412).all()
        for _, row in frame.iterrows():
            actual = calculate_metrics(row[COUNTS], int(row.Lambda))
            np.testing.assert_allclose(row[MEASURES].to_numpy(float), list(actual.values()), atol=1e-10, rtol=0)
        frames.append(frame.assign(Experiment=exp))
    combined = pd.concat(frames, ignore_index=True)
    baseline = pd.read_csv(results_dir / "experiment4_all_comparisons.csv", dtype={"Vocabulary Size": str})
    pd.testing.assert_frame_equal(combined, baseline[combined.columns], check_dtype=False, atol=1e-10)
    np.testing.assert_allclose(baseline["Baseline Wacc"], baseline.Lambda * 2412 / (baseline.Lambda * 2412 + 481), atol=1e-10)
    np.testing.assert_allclose(baseline["Baseline TCR"], 1.0)
    exp2 = frames[1].set_index(["Corpus", "Lambda"]).sort_index()
    pooled = folds.groupby(["Corpus", "Lambda"])[COUNTS].sum().sort_index()
    pd.testing.assert_frame_equal(pooled, exp2[COUNTS], check_dtype=False)
    print("PASS: 60 configurations, all metrics, baseline, and Experiment 2 fold sums.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    exp2 = pd.read_csv(args.results_dir / "experiment2.csv")
    sizes = exp2["Vocabulary Size"].unique()
    if len(sizes) != 1:
        raise ValueError("Experiment 2 must use one selected vocabulary size")
    n = "all" if str(sizes[0]) == "all" else int(sizes[0])
    documents, matrices, _ = prepare_data(args.dataset)
    folds = fold_metrics(documents, matrices, n)
    tests = paired_tests(folds)
    validate_saved(args.results_dir, folds)
    folds.to_csv(args.results_dir / "lemmatization_fold_metrics.csv", index=False)
    tests.to_csv(args.results_dir / "lemmatization_paired_tests.csv", index=False)
    print("\nExploratory paired t-tests (Holm adjustment across six tests):")
    print(tests.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nVerification completed successfully.")


if __name__ == "__main__":
    main()
