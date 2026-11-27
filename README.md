# Prediction of Identical Twins Using Machine Learning

TwinPair is an academic machine learning research application for comparing Gaussian Naive Bayes and Random Forest on **existing same-sex adult twin pairs**. It uses biometric similarity to explore recorded zygosity (monozygotic or dizygotic), not to predict a future twin pregnancy or establish genetic identity.

## Quick start (Windows / VS Code)

Use Python 3.11–3.13. The private project package contains a converted dataset and both trained models. Open this project directory in VS Code and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8000. Alternatively, double-click `start.bat`.

## Reproduce real-data training

Review [dataset sources and terms](data/SOURCES.md). To retrain using the included CSV:

```powershell
.\.venv\Scripts\python.exe setup_data.py --confirm-terms --csv data/twinData.csv
```

The CSV contains six necessary columns converted from the supplied OpenMx R data file. The original file contains 3,808 rows; 2,720 eligible adult same-sex records remained after filtering. A 2,176-record training set and 544-record holdout were used. The model was selected by four-fold training-only cross-validation.

## Measured holdout performance

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian Naive Bayes | 75.00% | 69.53% | 74.22% | 91.74% | 82.06% | 77.52% |
| Random Forest | 74.45% | 70.34% | 75.64% | 87.02% | 80.93% | 77.98% |
| Majority baseline | 62.32% | 50.00% | 62.32% | 100.00% | 76.78% | 50.00% |

Random Forest was selected using cross-validation balanced accuracy (70.42% versus 66.90%). Positive class: MZ. See `results/metrics.json` for the aggregate report. These results are from a single internal holdout, not independent clinical validation.

## Public repository versus private package

The supplied participant CSV and trained artifacts are included for local use only. Git ignores them by default; verify the applicable dataset and derived-model permissions before redistribution. Public repository users can supply their own authorized CSV or follow the R export instructions. Synthetic fixtures remain solely for reproducible software tests and optional demo mode.

## Research workflow

```mermaid
flowchart LR
    A[CSV input] --> B[Validate and filter]
    B --> C[Symmetric biometric features]
    C --> D[Family-grouped train/test split]
    D --> E[Training-only 4-fold CV]
    E --> F[Select by balanced accuracy]
    F --> G[Evaluate both on held-out test]
    G --> H[Local web dashboard]
```

- Raw inputs: age in years, two heights in metres, two weights in kilograms.
- Features: shared age, mean height and weight, absolute pairwise differences, mean BMI and BMI difference. Swapping twins leaves the feature vector unchanged.
- Labels: MZ codes 1, 2, 6, 7; same-sex DZ codes 3, 4, 8, 9. Opposite-sex pairs are excluded, as are incomplete/out-of-range records and exact duplicates. Conflicting family labels are rejected.
- Family IDs and zygosity codes never enter the feature vector. Families cannot occur in both train and test or across a CV fold boundary.
- A fixed seed gives reproducible splits. Both classifiers are compared with a majority-class baseline. Model selection uses training CV balanced accuracy, not the holdout. The test split is approximately 20%.
- Dashboard shows accuracy, balanced accuracy, precision, recall, F1, ROC AUC, confusion matrices, CV results and Random Forest feature importance. MZ is the positive class. The report includes input-file SHA-256 and software version.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Local HTTP service and prediction endpoint |
| `index.html` | Responsive dashboard and model comparison |
| `features.py` | Input validation and symmetric feature engineering |
| `train.py` | Family-grouped CV and held-out evaluation |
| `setup_data.py` | Dataset download or CSV import |
| `demo.py` | Synthetic test fixture |
| `data/SOURCES.md` | Dataset provenance and terms |
| `tests/` | Automated tests |
| `.github/workflows/tests.yml` | GitHub Actions test workflow |

Run tests with `python -m unittest discover -s tests -v`. The server exposes `GET /health`, `GET /metrics` and `POST /predict` (JSON keys: age, ht1, ht2, wt1, wt2). It binds only to localhost and stores no submitted measurements.

## Limitations and responsible use

Biometric similarity alone cannot confirm zygosity. This study is limited to existing adult same-sex pairs; performance may vary across cohorts and populations. Model scores are uncalibrated. No external or clinical validation has been performed. Synthetic scores must not be represented as actual research outcomes. Review dataset terms before redistribution. Keep raw participant data and model artifacts out of GitHub unless permissions allow. Load only trusted, locally generated joblib files.
