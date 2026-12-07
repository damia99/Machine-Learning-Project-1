
# Cost-Sensitive Naive Bayesian Anti-Spam Filtering

Machine Learning Group Assignment 1

## Project Overview

Implementation and evaluation of a cost-sensitive
Multinomial Naive Bayes spam classifier using the
Ling-Spam corpus.

## Project Structure

- preprocessing.py - Corpus loading and tokenization
- feature_selection.py - Binary Mutual Information
- classifier.py - Naive Bayes classifier (pending)
- metrics.py - Performance evaluation metrics
- test_metrics.py - Evaluation and edge-case testing
- plot_metrics.py - Simulated metric visualization
- experiments.py - Experimental evaluation (pending)

## Requirements

Python 3.10

Install dependencies:

    python -m pip install -r requirements.txt

## Dataset Setup

Download the Ling-Spam corpus from PutraBLAST.

Extract the dataset into the project directory:

    lingspam_public/
        lingspam_public/
            bare/
            stop/
            lemm/
            lemm_stop/

Preserve the original part1 to part10 folders.

## Running the Project

Test data preprocessing:

    python preprocessing.py

Test feature selection:

    python feature_selection.py

Test evaluation metrics:

    python test_metrics.py

Generate preliminary graphs:

    python plot_metrics.py

## Implementation Progress

- [x] Task 1 - Data Preprocessing
- [x] Task 1 - Mutual Information Feature Selection
- [ ] Task 2 - Multinomial Naive Bayes Classifier
- [x] Task 3 - Measurements Implementation
- [ ] Task 4 - Experiments

## Notes

The current Task 3 testing results and figures
are based on simulated confusion matrix values.
Actual experimental results require integration
with the Task 2 classifier.
