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
├── Task_4_Experiments.ipynb
├── requirements.txt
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

Python 3.10 is used for local development.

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

Extract the Ling-Spam dataset and ensure its location matches the corpus path configured in `preprocessing.py`.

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

## Running in Google Colab

1. Obtain access to the private GitHub repository.
2. Download the latest repository as a ZIP file.
3. Open `Task_4_Experiments.ipynb` in Google Colab.
4. Upload the repository ZIP and Ling-Spam dataset as instructed in the notebook.
5. Run all notebook cells.
6. Export the generated results and graphs.

Both local Python scripts and Google Colab use the same shared classifier, preprocessing, feature selection and evaluation functions.

## Experimental Outputs

Generated CSV results are stored in `results/`.

Generated graphs are stored in `figures/`.

## GitHub Collaboration

| Branch | Purpose |
|---|---|
| main | Shared implementation and verified code |
| damia | Individual contributions |
| zarf | Individual contributions |
| afifah | Individual contributions |

Group members should work on their respective branches and submit pull requests before merging changes into the main branch.

## Project Status

- [x] Task 1 – Data Preprocessing and Feature Selection
- [x] Task 2 – Classifier Implementation
- [x] Task 3 – Performance Measurements
- [x] Integration Testing
- [x] Task 4 – Experimental Implementation
- [ ] Complete Experimental Execution
- [ ] Validate Experimental Results
- [ ] Results and Discussion
- [ ] Final Report

## Reference

Androutsopoulos, I., Koutsias, J., Chandrinos, K. V., Paliouras, G., & Spyropoulos, C. D. (2000). An Evaluation of Naive Bayesian Anti-Spam Filtering.

Mitchell, T. M. (1997). Machine Learning. McGraw-Hill.