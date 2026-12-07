
import matplotlib.pyplot as plt
from pathlib import Path
from metrics import evaluate_metrics

# Create output folder
output_dir = Path(__file__).parent / "figures"
output_dir.mkdir(exist_ok=True)

# Simulated micro-averaged confusion matrix
TP = 453
TN = 2399
FP = 12
FN = 28

lambdas = [1, 9, 99]
labels = [str(lam) for lam in lambdas]

# Calculate metrics
results = [
    evaluate_metrics(TP, TN, FP, FN, lam)
    for lam in lambdas
]

wacc = [
    result["Weighted Accuracy"] * 100
    for result in results
]

tcr = [
    result["TCR"]
    for result in results
]

# Figure 1: Weighted Accuracy
plt.figure(figsize=(8, 5))

plt.plot(labels, wacc, marker="o", linewidth=2)

plt.title("Weighted Accuracy vs Cost Factor (Simulated)")
plt.xlabel("Cost Factor (Lambda)")
plt.ylabel("Weighted Accuracy (%)")
plt.grid(True, alpha=0.3)

for x, y in zip(labels, wacc):
    plt.annotate(
        f"{y:.2f}%",
        (x, y),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center"
    )

plt.ylim(98, 100)
plt.tight_layout()

plt.savefig(
    output_dir / "weighted_accuracy.png",
    dpi=300
)

# Figure 2: Total Cost Ratio
plt.figure(figsize=(8, 5))

plt.plot(
    labels,
    tcr,
    marker="o",
    linewidth=2,
    label="Simulated Classifier"
)

plt.axhline(
    y=1,
    linestyle="--",
    label="No-Filter Baseline"
)

plt.title("Total Cost Ratio vs Cost Factor (Simulated)")
plt.xlabel("Cost Factor (Lambda)")
plt.ylabel("Total Cost Ratio (TCR)")
plt.grid(True, alpha=0.3)
plt.legend()

for x, y in zip(labels, tcr):
    plt.annotate(
        f"{y:.4f}",
        (x, y),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center"
    )

plt.ylim(0, max(tcr) * 1.2)
plt.tight_layout()

plt.savefig(
    output_dir / "total_cost_ratio.png",
    dpi=300
)

print("Figures generated successfully!")
print(f"Saved in: {output_dir}")

# Display all figures
plt.show()
