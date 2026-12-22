# Machine Learning Project 1

## Cost-Sensitive Naive Bayesian Anti-Spam Filtering

This project implements and evaluates a Multinomial Naive Bayes spam classifier from scratch using the Ling-Spam corpus and cost-sensitive evaluation metrics.

## Project Objectives

- Implement Multinomial Naive Bayes from scratch.
- Apply Binary Mutual Information (MI) for feature selection.
- Evaluate the effects of vocabulary size, preprocessing and training-corpus size.
- Investigate asymmetric misclassification costs.
- Compare classifier performance against a no-filter baseline.

## Dataset

The Ling-Spam corpus contains 2,893 emails:

- Ham: 2,412 emails
- Spam: 481 emails

The dataset contains four preprocessing versions:

- Bare
- Stop
- Lemm
- Lemm_Stop

Each version contains ten predefined folds (part1–part10), which are preserved throughout the experiments.

The dataset is not included in this repository. Obtain it separately from the course materials.

## Project Structure

```
Machine-Learning-Project-1/
│
├── preprocessing.py
├── feature_selection.py
├── naive_bayes.py
├── metrics.py
├── test_metrics.py
├── test_integration.py
├── experiment_utils.py
├── experiment_1.py
├── experiment_2.py
├── experiment_3.py
├── experiment_4.py
├── run_experiments.py
├── verify_lemmatization.py
├── plot_metrics.py
├── Task_4_Experiments.ipynb
├── requirements.txt
├── requirements-validated.txt
├── README.md
├── .gitignore
│
├── results/
└── figures/
```

## Task 1 – Data Preprocessing and Feature Selection

- Corpus loading and tokenization.
- Term-frequency matrix construction.
- Binary Mutual Information feature ranking.
- Training-only feature selection to prevent data leakage.

Files:
- `preprocessing.py`
- `feature_selection.py`

## Task 2 – Classifier Implementation

- Multinomial Naive Bayes implemented from scratch.
- Class prior and word likelihood estimation.
- Laplace smoothing.
- Log-space inference.
- Cost-sensitive classification using λ = 1, 9 and 99.

File:
- `naive_bayes.py`

## Task 3 – Performance Measurements

The following evaluation metrics are implemented:

- Confusion matrix (TP, TN, FP, FN)
- Weighted Accuracy (Wacc)
- Spam Precision
- Spam Recall
- Total Cost Ratio (TCR)
- Micro-averaged evaluation

Files:
- `metrics.py`
- `test_metrics.py`
- `test_integration.py`

## Task 4 – Experimental Evaluation

### Experiment 1: Effect of Vocabulary Size

Evaluate vocabulary sizes of 50, 100, 500, 1000, 5000 and all available training features using the Lemm_Stop corpus.

### Experiment 2: Effect of Preprocessing

Compare Bare, Stop, Lemm and Lemm_Stop using the optimal vocabulary size obtained from Experiment 1.

### Experiment 3: Effect of Training-Corpus Size

Evaluate training-corpus sizes from 10% to 100% using stratified subsampling while preserving the original test folds.

### Experiment 4: Cost Threshold vs. No-Filter Baseline

Compare Weighted Accuracy and Total Cost Ratio against the no-filter baseline under different misclassification costs.

## Local Environment Setup

Use a virtual environment. The original report documents its Python 3.13.5 environment. The separate `requirements-validated.txt` records the direct dependencies in the project's local Python 3.9.0 environment used for the final repository check.

Clone the repository:

```bash
git clone https://github.com/damia99/Machine-Learning-Project-1.git
cd Machine-Learning-Project-1
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For the recorded local Python 3.9.0 environment, use `pip install -r requirements-validated.txt` instead. The pinned requirements are not intended for Python 3.13.

Extract the original Ling-Spam archive into `lingspam_public/` directly under the project folder. The four version folders (`bare`, `stop`, `lemm`, `lemm_stop`) must each contain `part1` through `part10`. Do not create new random folds or commit the dataset.

## Running Tests

Test evaluation metrics:

```bash
python test_metrics.py
```

Test the integration of Tasks 1–3:

```bash
python test_integration.py
```

Test the shared experiment engine:

```bash
python experiment_utils.py
```

## Running the Experiments Locally

Run Experiment 1:

```bash
python run_experiments.py --until 1
```

Run Experiments 1 and 2:

```bash
python run_experiments.py --until 2
```

Run Experiments 1, 2 and 3:

```bash
python run_experiments.py --until 3
```

Run all four experiments:

```bash
python run_experiments.py
```

The experiments execute sequentially, automatically passing the selected vocabulary size and preprocessing configuration to subsequent experiments.

Reproduce the exploratory paired-fold lemmatization comparison in Table 4 and independently verify the 60 pooled rows against their confusion counts and no-filter baselines:

```bash
python verify_lemmatization.py
```

The script compares fold-level weighted accuracy for Bare vs. Lemm and Stop vs. Lemm_Stop at each of the three cost factors. It performs paired, two-sided t-tests with Holm adjustment across six comparisons and checks that the fold confusion counts reproduce Experiment 2. Because training folds overlap and the same cross-validation data selected the vocabulary, the significance tests are exploratory, not independent validation.

## Running in Google Colab

1. Open the public GitHub repository.
2. Download the latest `main` branch as a ZIP file.
3. Open `Task_4_Experiments.ipynb` in Google Colab.
4. Upload the repository ZIP and Ling-Spam dataset as instructed in the notebook.
5. Run all notebook cells.
6. Export the generated results and graphs.

Both local Python scripts and Google Colab use the same shared classifier, preprocessing, feature selection and evaluation functions.
The notebook also reproduces the paired-fold analysis after Experiment 4 and exports only the actual experimental graphs and CSV results.

## Experimental Outputs

Generated CSV results are stored in `results/`: Experiment 1 has 18 configurations, Experiment 2 has 12, Experiment 3 has 30, and Experiment 4 compares all 60 rows with the no-filter baseline. The verification script also generates `lemmatization_fold_metrics.csv` and `lemmatization_paired_tests.csv`.

The four actual experimental graphs used in the report are stored in `figures/`:

- `experiment1_wacc.png` and `experiment1_tcr.png`
- `experiment3_wacc.png` and `experiment3_tcr.png`

`plot_metrics.py` and its `weighted_accuracy.png` and `total_cost_ratio.png` outputs are simulated demonstrations for testing only. They are not the experimental graphs or evidence used in the report.

The selected vocabulary size is 100 (mean TCR 3.676), and the selected preprocessing configuration is Lemm (mean TCR 4.104). The observed learning curves peak at 40% training. All 20 configurations with λ = 99 fall below the no-filter baseline (TCR < 1), despite high weighted accuracy; all 40 configurations with λ = 1 or 9 exceed the baseline.

The local validation run completed `test_metrics.py`, `test_integration.py`, `run_experiments.py`, and `verify_lemmatization.py` using the original corpus. The eight previously saved CSV files matched the rerun project results; the six exploratory paired tests also matched the final report to its displayed precision. No classifier or experiment parameters were changed.



## Project Status

- [x] Task 1 – Data Preprocessing and Feature Selection
- [x] Task 2 – Classifier Implementation
- [x] Task 3 – Performance Measurements
- [x] Integration Testing
- [x] Task 4 – Experimental Implementation
- [x] Complete Experimental Execution
- [x] Validate Experimental Results
- [x] Results and Discussion
- [x] Final Report

## Reference

Androutsopoulos, I., Koutsias, J., Chandrinos, K. V., Paliouras, G., & Spyropoulos, C. D. (2000). An Evaluation of Naive Bayesian Anti-Spam Filtering.

Mitchell, T. M. (1997). Machine Learning. McGraw-Hill.
