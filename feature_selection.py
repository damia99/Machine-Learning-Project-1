
import numpy as np
import pandas as pd

from preprocessing import (
    load_corpus,
    build_matrices,
    get_version_data,
    VERSIONS
)


VOCABULARY_SIZES = [50, 100, 500, 1000, 5000, "all"]


# Calculate Binary Mutual Information
def rank_mi(X_train, y_train):

    X_binary = (X_train > 0).astype(int)
    y_train = np.array(y_train)

    total = len(y_train)
    mi = np.zeros(X_train.shape[1])

    # Word presence and absence counts
    x_present = np.asarray(
        X_binary.sum(axis=0)
    ).ravel()

    x_absent = total - x_present

    for c in ["Spam", "Ham"]:

        mask = y_train == c
        n_c = mask.sum()

        if n_c == 0:
            continue

        present = np.asarray(
            X_binary[mask].sum(axis=0)
        ).ravel()

        absent = n_c - present

        for counts, x_counts in [
            (present, x_present),
            (absent, x_absent)
        ]:

            valid = counts > 0

            mi[valid] += (
                counts[valid] / total
            ) * np.log2(
                counts[valid] * total /
                (x_counts[valid] * n_c)
            )

    # Exclude words not present in training data
    candidates = np.flatnonzero(x_present > 0)

    # Rank features by descending MI score
    ranked = candidates[
        np.argsort(-mi[candidates], kind="stable")
    ]

    return ranked, mi


# Select top N features
def select_features(ranked, N):

    if N == "all":
        return ranked

    return ranked[:N]


# Rank features for all 10 folds
def build_mi_rankings(documents, matrices):

    mi_rankings = {}

    for version in VERSIONS:

        X, y, folds = get_version_data(
            documents, matrices, version
        )

        mi_rankings[version] = {}

        for test_fold in range(1, 11):

            # Exclude the held-out test fold
            train_mask = folds != test_fold

            ranked, scores = rank_mi(
                X[train_mask],
                y[train_mask]
            )

            mi_rankings[version][test_fold] = {
                "ranked": ranked,
                "scores": scores
            }

        print(
            f"{version}: 10 folds ranked successfully"
        )

    return mi_rankings


# Test feature selection
if __name__ == "__main__":

    print("Loading Ling-Spam corpus...")

    documents = load_corpus()

    print("Building term-frequency matrices...")

    matrices, vectorizers = build_matrices(documents)

    print("\nCalculating Binary Mutual Information...")

    mi_rankings = build_mi_rankings(
        documents, matrices
    )

    # Test feature selection using Lemm_Stop
    version = "lemm_stop"
    test_fold = 1

    result = mi_rankings[version][test_fold]

    ranked = result["ranked"]
    scores = result["scores"]

    print("\n--- Feature Selection Test ---")
    print("Corpus:", version)
    print("Test fold:", test_fold)

    for N in VOCABULARY_SIZES:

        selected = select_features(ranked, N)

        print(
            f"N = {N} | Selected features: {len(selected)}"
        )

    # Display top 10 MI features
    words = vectorizers[version].get_feature_names_out()
    top = ranked[:10]

    mi_table = pd.DataFrame({
        "Rank": range(1, len(top) + 1),
        "Token": words[top],
        "MI Score": scores[top]
    })

    print("\n--- Top 10 MI Features ---")
    print(mi_table.to_string(index=False))

    print("\nFeature selection completed successfully!")
