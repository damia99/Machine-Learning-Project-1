# Final reproducibility check

Validated against the group repository's main branch (commit `7fda6b5071ee82879c4d328528db8bb374f14f08`) and the updated assignment report.

## Results

- `test_metrics.py`: completed successfully (including no predicted Spam, perfect classification, and high false positives).
- `test_integration.py`: completed successfully on the original Ling-Spam corpus; N = 100, Lemm_Stop, all ten folds and all three cost factors.
- `run_experiments.py`: completed all experiments; 18 vocabulary configurations, 12 preprocessing configurations, 30 learning-curve configurations and 60 baseline comparisons.
- `verify_lemmatization.py`: all 60 pooled result rows, metrics, baseline comparisons and Experiment 2 fold sums validated; all six paired tests matched Table 4 to its displayed precision.
- The eight existing CSV files matched the rerun project files (numeric differences no greater than 1e-12). The existing integration CSV was unchanged; the independently rerun integration test also reproduced its counts and metrics.
- The four actual report graphs were regenerated. The two simulated graphs are retained only as clearly documented testing examples.
- The updated Google Colab notebook was checked for valid JSON and Python cell syntax. Its new verification cell calls the same locally tested verification functions; the notebook itself was not executed in Google Colab.

## Local test environment

Python 3.9.0, NumPy 2.0.2, pandas 2.3.3, SciPy 1.13.1, Matplotlib 3.9.4, scikit-learn 1.6.1. See `requirements-validated.txt`. (The earlier report documents a different verified environment.)

The original dataset is excluded. Obtain `lingspam_public.tar.gz` from the course materials and extract it into `lingspam_public/`. The original ten folds must be preserved.

## Merge into the original group repository

The important updated files are `README.md`, `requirements-validated.txt`, `verify_lemmatization.py`, `Task_4_Experiments.ipynb`, `VALIDATION.md`, `results/lemmatization_fold_metrics.csv`, and `results/lemmatization_paired_tests.csv`. The existing implementation and original experimental results do not require replacement; the full reproduction snapshot is supplied for convenience.

The `validation_logs/` directory records the local runs. Paths to the local project, where present, have been shortened to `<project>` to avoid publishing user-specific folder paths.
