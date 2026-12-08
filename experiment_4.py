
import pandas as pd

from experiment_utils import (
    compare_with_baseline,
    save_results
)

from preprocessing import get_version_data


def run_experiment_4(
    documents,
    matrices,
    best_version,
    exp1,
    exp2,
    exp3
):
    print("\n--- EXPERIMENT 4 ---")

    # Retrieve actual class labels
    _, y, _ = get_version_data(
        documents,
        matrices,
        best_version
    )

    # Combine all previous experiments
    all_configs = pd.concat(
        [
            exp1.assign(Experiment=1),
            exp2.assign(Experiment=2),
            exp3.assign(Experiment=3)
        ],
        ignore_index=True
    )

    # Compare against no-filter baseline
    comparison = compare_with_baseline(
        all_configs,
        y
    )

    save_results(
        comparison,
        "experiment4_all_comparisons.csv"
    )

    # Extract best preprocessing configuration
    chosen = comparison[
        (comparison["Experiment"] == 2)
        &
        (comparison["Corpus"] == best_version)
    ].copy()

    cols = [
        "Corpus",
        "Vocabulary Size",
        "Lambda",
        "Weighted Accuracy",
        "Baseline Wacc",
        "TCR",
        "Baseline TCR"
    ]

    report4 = chosen[cols].copy()

    report4[
        ["Weighted Accuracy", "Baseline Wacc"]
    ] *= 100

    report4 = report4.rename(
        columns={
            "Weighted Accuracy": "Wacc (%)",
            "Baseline Wacc": "Baseline Wacc (%)"
        }
    )

    save_results(
        report4,
        "experiment4_report_table.csv"
    )

    print("\nNo-Filter Baseline Comparison:")

    print(
        report4.round(4).to_string(index=False)
    )

    # Identify configurations worse than no filter
    poor = comparison[
        comparison["TCR"] < 1
    ].sort_values(
        "Weighted Accuracy",
        ascending=False
    )

    save_results(
        poor,
        "experiment4_poor_tcr.csv"
    )

    print(
        "\nConfigurations with TCR < 1:",
        len(poor)
    )

    print(
        poor[
            [
                "Experiment",
                "Corpus",
                "Vocabulary Size",
                "Training Percentage",
                "Lambda",
                "Weighted Accuracy",
                "Baseline Wacc",
                "TCR"
            ]
        ].round(6).to_string(index=False)
    )

    return comparison
