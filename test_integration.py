
import numpy as np

from preprocessing import (
    load_corpus,
    build_matrices,
    get_version_data
)

from feature_selection import (
    rank_mi,
    select_features
)

from naive_bayes import MultinomialNB

from metrics import (
    confusion_counts,
    micro_evaluate
)


# Experiment settings
VERSION = "lemm_stop"
N = 100
LAMBDAS = [1, 9, 99]


# Task 1: Load dataset
print("Loading Ling-Spam corpus...")

documents = load_corpus()

print("Building term-frequency matrices...")

matrices, vectorizers = build_matrices(documents)

X, y, folds = get_version_data(
    documents, matrices, VERSION
)


# Store confusion counts for each lambda
fold_results = {
    lam: [] for lam in LAMBDAS
}


# Run 10-fold cross-validation
for test_fold in range(1, 11):

    print(f"Processing fold {test_fold}/10...")

    train_mask = folds != test_fold
    test_mask = folds == test_fold

    X_train = X[train_mask]
    X_test = X[test_mask]

    y_train = y[train_mask]
    y_test = y[test_mask]


    # Task 1: Feature selection
    ranked, scores = rank_mi(
        X_train, y_train
    )

    selected = select_features(ranked, N)

    X_train = X_train[:, selected]
    X_test = X_test[:, selected]


    # Convert string labels into numerical labels
    y_train_num = (y_train == "Spam").astype(int)
    y_test_num = (y_test == "Spam").astype(int)


    # Task 2: Train classifier
    model = MultinomialNB(alpha=1.0)

    model.fit(X_train, y_train_num)


    # Task 3: Evaluate each cost factor
    for lam in LAMBDAS:

        y_pred = model.predict(
            X_test, lam=lam
        )

        counts = confusion_counts(
            y_test_num, y_pred
        )

        fold_results[lam].append(counts)


# Display actual micro-averaged results
print("\n--- ACTUAL LING-SPAM RESULTS ---")

print("Corpus:", VERSION)
print("Vocabulary size:", N)

for lam in LAMBDAS:

    results = micro_evaluate(
        fold_results[lam], lam
    )

    print(f"\nLambda = {lam}")

    for key, value in results.items():

        if key == "Lambda":
            continue

        if value is None:
            print(f"{key}: N/A")

        elif value == float("inf"):
            print(f"{key}: Infinity")

        elif key in ["TP", "TN", "FP", "FN"]:
            print(f"{key}: {value}")

        else:
            print(f"{key}: {value:.4f}")


print("\nIntegration completed successfully!")
