
from experiment_utils import (
    run_preprocessing_experiment,
    VERSIONS,
    save_results
)


def run_experiment_2(
    documents,
    matrices,
    optimal_N,
    choose_best
):
    print("\n--- EXPERIMENT 2 ---")

    exp2 = run_preprocessing_experiment(
        documents,
        matrices,
        optimal_N
    )

    save_results(exp2, "experiment2.csv")

    # Prepare comparison table
    table2 = exp2[
        [
            "Corpus",
            "Lambda",
            "Precision",
            "Recall",
            "Weighted Accuracy",
            "TCR"
        ]
    ].copy()

    table2["Weighted Accuracy"] *= 100

    table2 = table2.rename(
        columns={
            "Weighted Accuracy":
            "Weighted Accuracy (%)"
        }
    )

    save_results(
        table2,
        "experiment2_report_table.csv"
    )

    print("\nPreprocessing Comparison:")

    print(
        table2.round(4).fillna("N/A")
        .to_string(index=False)
    )

    # Select best preprocessing version
    best_version = choose_best(
        exp2,
        "Corpus",
        VERSIONS
    )

    print(
        "\nBest preprocessing version:",
        best_version
    )

    # Analyse lemmatization
    for before, after in [
        ("bare", "lemm"),
        ("stop", "lemm_stop")
    ]:

        a = exp2[
            exp2["Corpus"] == before
        ].set_index("Lambda")

        b = exp2[
            exp2["Corpus"] == after
        ].set_index("Lambda")

        metrics = [
            "Precision",
            "Recall",
            "Weighted Accuracy",
            "TCR"
        ]

        delta = b[metrics] - a[metrics]

        delta["Weighted Accuracy"] *= 100

        print(
            f"\n{after} minus {before} "
            "(Wacc in percentage points):"
        )

        print(delta.round(4))

    return exp2, best_version
