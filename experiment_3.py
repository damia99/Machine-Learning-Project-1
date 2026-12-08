
from experiment_utils import (
    run_learning_curve,
    TRAINING_PERCENTAGES,
    save_results
)


def run_experiment_3(
    documents,
    matrices,
    best_version,
    optimal_N,
    plot_curves
):
    print("\n--- EXPERIMENT 3 ---")

    print("Corpus:", best_version)
    print("Vocabulary Size:", optimal_N)

    exp3 = run_learning_curve(
        documents,
        matrices,
        best_version,
        optimal_N
    )

    save_results(exp3, "experiment3.csv")

    print(exp3.to_string(index=False))

    # Weighted Accuracy learning curve
    plot_curves(
        exp3,
        "Training Percentage",
        TRAINING_PERCENTAGES,
        "Weighted Accuracy",
        "experiment3_wacc.png",
        "Experiment 3: Weighted Accuracy Learning Curve"
    )

    # TCR learning curve
    plot_curves(
        exp3,
        "Training Percentage",
        TRAINING_PERCENTAGES,
        "TCR",
        "experiment3_tcr.png",
        "Experiment 3: TCR Learning Curve"
    )

    return exp3
