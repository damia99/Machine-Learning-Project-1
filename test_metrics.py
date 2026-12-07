
from metrics import micro_evaluate

# Simulated results from 10 folds
# Format: (TP, TN, FP, FN)

fold_results = [
    (45, 240, 1, 3),
    (46, 239, 2, 2),
    (44, 241, 0, 4),
    (47, 240, 1, 1),
    (43, 238, 3, 5),
    (45, 241, 0, 3),
    (46, 240, 1, 2),
    (44, 239, 2, 4),
    (47, 241, 0, 1),
    (46, 240, 2, 3)
]

lambdas = [1, 9, 99]

print("--- 10-Fold Micro-Averaged Results ---")

for lam in lambdas:
    results = micro_evaluate(fold_results, lam)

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


from metrics import evaluate_metrics

# Edge-case testing
print("\n--- Edge Case Testing ---")

test_cases = {
    "No Spam Predicted": (0, 2412, 0, 481),
    "Perfect Classification": (481, 2412, 0, 0),
    "High False Positives": (450, 2362, 50, 31)
}

for case_name, counts in test_cases.items():

    TP, TN, FP, FN = counts

    print(f"\n=== {case_name} ===")

    for lam in [1, 9, 99]:

        results = evaluate_metrics(TP, TN, FP, FN, lam)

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
