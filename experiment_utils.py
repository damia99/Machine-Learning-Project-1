
from pathlib import Path

import numpy as np
import pandas as pd

# Task 1
from preprocessing import (
    load_corpus,
    build_matrices,
    get_version_data
)

from feature_selection import (
    rank_mi,
    select_features
)

# Task 2
from naive_bayes import MultinomialNB

# Task 3
from metrics import (
    confusion_counts,
    micro_evaluate,
    evaluate_metrics
)


# ==========================================
# EXPERIMENT SETTINGS
# ==========================================

LAMBDAS = [1, 9, 99]

VOCABULARY_SIZES = [
    50, 100, 500, 1000, 5000, "all"
]

VERSIONS = [
    "bare", "stop", "lemm", "lemm_stop"
]

TRAINING_PERCENTAGES = list(range(10, 101, 10))

RANDOM_SEED = 42

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"

FIGURES_DIR = BASE_DIR / "figures"


# ==========================================
# 1. PREPARE DATA
# ==========================================

def prepare_data(dataset_path=None):
    """
    Load and tokenize the corpus once.
    Build term-frequency matrices in memory.
    """

    print("Loading Ling-Spam corpus...")

    if dataset_path is None:
        documents = load_corpus()
    else:
        documents = load_corpus(Path(dataset_path))

    print("Building term-frequency matrices...")

    matrices, vectorizers = build_matrices(documents)

    print("Dataset prepared successfully.")

    return documents, matrices, vectorizers


# ==========================================
# 2. STRATIFIED TRAINING SUBSAMPLING
# ==========================================

def stratified_subsample(
    y_train,
    training_percentage,
    random_seed=RANDOM_SEED
):
    """
    Select a percentage of training examples
    while preserving the Spam/Ham distribution.
    """

    if not 0 < training_percentage <= 100:
        raise ValueError(
            "Training percentage must be between 0 and 100."
        )

    y_train = np.asarray(y_train)

    if training_percentage == 100:
        return np.arange(len(y_train))

    rng = np.random.default_rng(random_seed)

    selected_indices = []

    for label in np.unique(y_train):

        class_indices = np.flatnonzero(
            y_train == label
        )

        sample_size = max(
            1,
            int(
                len(class_indices)
                * training_percentage / 100
            )
        )

        sampled = rng.permutation(
            class_indices
        )[:sample_size]

        selected_indices.extend(sampled)

    return np.sort(
        np.array(selected_indices, dtype=int)
    )


# ==========================================
# 3. SHARED CROSS-VALIDATION ENGINE
# ==========================================

def run_cross_validation(
    documents,
    matrices,
    version="lemm_stop",
    vocabulary_sizes=(100,),
    training_percentage=100,
    lambdas=LAMBDAS,
    random_seed=RANDOM_SEED,
    verbose=True
):
    """
    Run 10-fold cross-validation using:

    - Training-only Binary Mutual Information
    - Multinomial Naive Bayes from scratch
    - Laplace smoothing
    - Cost-sensitive predictions
    - Micro-averaged evaluation metrics
    """

    vocabulary_sizes = list(vocabulary_sizes)
    lambdas = list(lambdas)

    if not 0 < training_percentage <= 100:
        raise ValueError("Invalid training percentage.")

    if any(lam <= 0 for lam in lambdas):
        raise ValueError("Lambda must be positive.")

    X, y, folds = get_version_data(
        documents,
        matrices,
        version
    )

    fold_results = {
        (N, lam): []
        for N in vocabulary_sizes
        for lam in lambdas
    }

    for test_fold in range(1, 11):

        if verbose:
            print(
                f"Corpus: {version} | "
                f"Training: {training_percentage}% | "
                f"Fold: {test_fold}/10"
            )

        # Keep the original test fold fixed
        train_mask = folds != test_fold
        test_mask = folds == test_fold

        X_train = X[train_mask]
        X_test = X[test_mask]

        y_train = y[train_mask]
        y_test = y[test_mask]

        # Stratified training subsampling
        if training_percentage < 100:

            selected_rows = stratified_subsample(
                y_train,
                training_percentage,
                random_seed + test_fold
            )

            X_train = X_train[selected_rows]
            y_train = y_train[selected_rows]

        # Calculate MI using training data only
        # Rank once per fold and training percentage
        ranked, _ = rank_mi(
            X_train,
            y_train
        )

        # Convert labels for the classifier
        y_train_num = (
            y_train == "Spam"
        ).astype(int)

        y_test_num = (
            y_test == "Spam"
        ).astype(int)

        for N in vocabulary_sizes:

            # Select top N features
            selected = select_features(
                ranked,
                N
            )

            if len(selected) == 0:
                raise ValueError(
                    "No training features available."
                )

            X_train_selected = X_train[:, selected]
            X_test_selected = X_test[:, selected]

            # Train the manually implemented classifier
            model = MultinomialNB(alpha=1.0)

            model.fit(
                X_train_selected,
                y_train_num
            )

            # Evaluate all three cost factors
            for lam in lambdas:

                y_pred = model.predict(
                    X_test_selected,
                    lam=lam
                )

                counts = confusion_counts(
                    y_test_num,
                    y_pred
                )

                fold_results[(N, lam)].append(
                    counts
                )

    # Aggregate counts across all 10 folds
    results = []

    for N in vocabulary_sizes:

        for lam in lambdas:

            metrics = micro_evaluate(
                fold_results[(N, lam)],
                lam
            )

            results.append({
                "Corpus": version,
                "Vocabulary Size": N,
                "Training Percentage": training_percentage,
                **metrics
            })

    return pd.DataFrame(results)


# ==========================================
# 4. EXPERIMENT 1
# Effect of Attribute-Set Size
# ==========================================

def run_vocabulary_experiment(
    documents,
    matrices
):

    print("\n--- Experiment 1 ---")

    return run_cross_validation(
        documents=documents,
        matrices=matrices,
        version="lemm_stop",
        vocabulary_sizes=VOCABULARY_SIZES,
        training_percentage=100
    )


# ==========================================
# 5. EXPERIMENT 2
# Effect of Preprocessing
# ==========================================

def run_preprocessing_experiment(
    documents,
    matrices,
    optimal_N
):

    print("\n--- Experiment 2 ---")

    all_results = []

    for version in VERSIONS:

        results = run_cross_validation(
            documents=documents,
            matrices=matrices,
            version=version,
            vocabulary_sizes=[optimal_N],
            training_percentage=100
        )

        all_results.append(results)

    return pd.concat(
        all_results,
        ignore_index=True
    )


# ==========================================
# 6. EXPERIMENT 3
# Effect of Training-Corpus Size
# ==========================================

def run_learning_curve(
    documents,
    matrices,
    best_version,
    optimal_N
):

    print("\n--- Experiment 3 ---")

    all_results = []

    for percentage in TRAINING_PERCENTAGES:

        results = run_cross_validation(
            documents=documents,
            matrices=matrices,
            version=best_version,
            vocabulary_sizes=[optimal_N],
            training_percentage=percentage
        )

        all_results.append(results)

    return pd.concat(
        all_results,
        ignore_index=True
    )


# ==========================================
# 7. EXPERIMENT 4
# No-Filter Baseline
# ==========================================

def no_filter_baseline(
    y,
    lambdas=LAMBDAS
):
    """
    Every email is classified as Ham.
    """

    y = np.asarray(y)

    y_true = (
        y == "Spam"
    ).astype(int)

    y_pred = np.zeros(
        len(y_true),
        dtype=int
    )

    TP, TN, FP, FN = confusion_counts(
        y_true,
        y_pred
    )

    results = []

    for lam in lambdas:

        metrics = evaluate_metrics(
            TP, TN, FP, FN, lam
        )

        results.append({
            "Model": "No Filter",
            **metrics
        })

    return pd.DataFrame(results)


def compare_with_baseline(
    classifier_results,
    y
):

    baseline = no_filter_baseline(y)

    baseline = baseline[
        [
            "Lambda",
            "Weighted Accuracy",
            "TCR"
        ]
    ].rename(columns={
        "Weighted Accuracy": "Baseline Wacc",
        "TCR": "Baseline TCR"
    })

    comparison = classifier_results.merge(
        baseline,
        on="Lambda",
        how="left"
    )

    return comparison


# ==========================================
# 8. EXPORT RESULTS
# ==========================================

def save_results(results, filename):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = RESULTS_DIR / filename

    results.to_csv(
        output_path,
        index=False,
        na_rep="N/A"
    )

    print(f"\nResults saved to: {output_path}")

    return output_path


# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

def display_results(results):

    print(
        results.to_string(
            index=False,
            na_rep="N/A",
            float_format=lambda x: f"{x:.4f}"
        )
    )


# ==========================================
# 10. TEST SHARED EXPERIMENT ENGINE
# ==========================================

if __name__ == "__main__":

    documents, matrices, vectorizers = prepare_data()

    results = run_cross_validation(
        documents=documents,
        matrices=matrices,
        version="lemm_stop",
        vocabulary_sizes=[100],
        training_percentage=100
    )

    print("\n--- Experiment Engine Test ---")

    display_results(results)

    save_results(
        results,
        "integration_test.csv"
    )

    print(
        "\nShared experiment engine completed successfully!"
    )
