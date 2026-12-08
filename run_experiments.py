
import argparse
import numpy as np
import matplotlib.pyplot as plt

from experiment_utils import (
    prepare_data,
    VERSIONS,
    LAMBDAS,
    FIGURES_DIR
)

from preprocessing import get_version_data

from experiment_1 import run_experiment_1
from experiment_2 import run_experiment_2
from experiment_3 import run_experiment_3
from experiment_4 import run_experiment_4


# ==========================================
# SHARED GRAPH FUNCTION
# ==========================================

def plot_curves(
    df,
    xcol,
    order,
    metric,
    filename,
    title
):
    fig, ax = plt.subplots(figsize=(8, 5))

    for lam in LAMBDAS:

        subset = df[
            df["Lambda"] == lam
        ].set_index(xcol).reindex(order)

        values = subset[metric].to_numpy(
            dtype=float
        )

        if metric == "Weighted Accuracy":
            values *= 100

        finite = np.isfinite(values)

        ax.plot(
            range(len(order)),
            np.where(finite, values, np.nan),
            marker="o",
            label=f"Lambda = {lam}"
        )

        # Handle infinite TCR
        for i in np.flatnonzero(
            np.isposinf(values)
        ):
            ax.annotate(
                f"Infinity (lambda={lam})",
                (
                    i,
                    0.96 - 0.06 * LAMBDAS.index(lam)
                ),
                xycoords=("data", "axes fraction"),
                ha="center"
            )

    if metric == "TCR":
        ax.axhline(
            1,
            linestyle="--",
            color="gray",
            label="No-filter baseline"
        )

    ax.set_xticks(
        range(len(order)),
        [str(x) for x in order]
    )

    if xcol == "Training Percentage":
        ax.set_xlabel("Training Percentage (%)")
    else:
        ax.set_xlabel("Vocabulary Size (N)")

    ax.set_ylabel(
        "Weighted Accuracy (%)"
        if metric == "Weighted Accuracy"
        else "TCR"
    )

    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Graph saved:", filename)


# ==========================================
# SELECT BEST CONFIGURATION
# ==========================================

def choose_best(df, column, order):

    # Highest mean TCR across all lambda values
    scores = df.groupby(
        column,
        sort=False
    )["TCR"].agg(
        lambda s: np.mean(
            s.to_numpy(dtype=float)
        )
    ).reindex(order)

    best = scores.idxmax()

    print("\nMean TCR Comparison:")
    print(scores.rename("Mean TCR").to_frame())

    return best


# ==========================================
# VALIDATE DATASET
# ==========================================

def validate_dataset(documents, matrices):

    print("\n--- DATASET VALIDATION ---")

    for version in VERSIONS:

        X, y, folds = get_version_data(
            documents,
            matrices,
            version
        )

        assert X.shape[0] == 2893
        assert set(folds) == set(range(1, 11))
        assert sum(y == "Spam") == 481
        assert sum(y == "Ham") == 2412

        print(
            version,
            X.shape,
            "Spam:", sum(y == "Spam"),
            "Ham:", sum(y == "Ham")
        )

    print("\nDataset validation passed.")


# ==========================================
# VALIDATE EXPERIMENTAL METRICS
# ==========================================

def validate_results(df, expected_rows):

    assert len(df) == expected_rows

    assert (df["TP"] + df["FN"] == 481).all()
    assert (df["TN"] + df["FP"] == 2412).all()

    lam = df["Lambda"]

    expected_wacc = (
        lam * df["TN"] + df["TP"]
    ) / (
        lam * (df["TN"] + df["FP"])
        + df["TP"] + df["FN"]
    )

    cost = lam * df["FP"] + df["FN"]

    expected_tcr = np.full(len(df), np.inf)

    np.divide(
        (df["TP"] + df["FN"]).to_numpy(dtype=float),
        cost.to_numpy(dtype=float),
        out=expected_tcr,
        where=cost.to_numpy() != 0
    )

    np.testing.assert_allclose(
        df["Weighted Accuracy"],
        expected_wacc,
        atol=0.00005,
        rtol=0
    )

    np.testing.assert_allclose(
        df["TCR"],
        expected_tcr,
        atol=0.00005,
        rtol=0
    )

    print("Experimental results validation passed.")


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--until",
        type=int,
        choices=[1, 2, 3, 4],
        default=4
    )

    args = parser.parse_args()

    print("=" * 55)
    print("TASK 4: COST-SENSITIVE SPAM FILTERING")
    print("=" * 55)

    # Load dataset once
    documents, matrices, vectorizers = prepare_data()

    validate_dataset(documents, matrices)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Experiment 1
    exp1, optimal_N = run_experiment_1(
        documents,
        matrices,
        plot_curves,
        choose_best
    )

    validate_results(exp1, 18)

    if args.until == 1:
        return

    # Experiment 2
    exp2, best_version = run_experiment_2(
        documents,
        matrices,
        optimal_N,
        choose_best
    )

    validate_results(exp2, 12)

    if args.until == 2:
        return

    # Experiment 3
    exp3 = run_experiment_3(
        documents,
        matrices,
        best_version,
        optimal_N,
        plot_curves
    )

    validate_results(exp3, 30)

    if args.until == 3:
        return

    # Experiment 4
    comparison = run_experiment_4(
        documents,
        matrices,
        best_version,
        exp1,
        exp2,
        exp3
    )

    assert len(comparison) == 60

    np.testing.assert_allclose(
        comparison["Baseline TCR"],
        1.0
    )

    # Final summary
    print("\n" + "=" * 55)
    print("FINAL EXPERIMENT SUMMARY")
    print("=" * 55)

    print("Optimal vocabulary size:", optimal_N)
    print("Best preprocessing version:", best_version)

    print("Experiment 1 configurations:", len(exp1))
    print("Experiment 2 configurations:", len(exp2))
    print("Experiment 3 configurations:", len(exp3))
    print("Experiment 4 comparisons:", len(comparison))

    print("\nAll four experiments completed successfully!")


if __name__ == "__main__":
    main()
