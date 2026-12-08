
from experiment_utils import (
    run_vocabulary_experiment,
    VOCABULARY_SIZES,
    save_results
)


def run_experiment_1(
    documents,
    matrices,
    plot_curves,
    choose_best
):
    print("\n--- EXPERIMENT 1 ---")

    exp1 = run_vocabulary_experiment(
        documents,
        matrices
    )

    save_results(exp1, "experiment1.csv")

    print(exp1.to_string(index=False))

    # Weighted Accuracy graph
    plot_curves(
        exp1,
        "Vocabulary Size",
        VOCABULARY_SIZES,
        "Weighted Accuracy",
        "experiment1_wacc.png",
        "Experiment 1: Weighted Accuracy vs Vocabulary Size"
    )

    # TCR graph
    plot_curves(
        exp1,
        "Vocabulary Size",
        VOCABULARY_SIZES,
        "TCR",
        "experiment1_tcr.png",
        "Experiment 1: TCR vs Vocabulary Size"
    )

    # Select optimal vocabulary size
    optimal_N = choose_best(
        exp1,
        "Vocabulary Size",
        VOCABULARY_SIZES
    )

    print(
        "\nOptimal vocabulary size (N*):",
        optimal_N
    )

    return exp1, optimal_N
