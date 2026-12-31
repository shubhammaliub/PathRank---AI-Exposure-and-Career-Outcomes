# Phase 4: PathRank data product

PathRank is a Streamlit web app built on the Phase 1–3 work. A student, worker or advisor enters the job they want, their field of study and their credential. The app returns:
- a verdict on whether the job is a good choice,
- the job's exact rank among 132 occupations,
- the Phase 2 random forest's odds that matching programs lead to the strongest career outcomes, and
- recommended changes, backed by model what-ifs.

Users can also explore all occupations with filters, or upload their own dataset to be cleaned, scored and evaluated.

Everything needed to reproduce the demo is in this folder.

## Folder contents

```
src/phase4/
├── app.py                     the Streamlit app (4 tabs)
├── pathrank_core.py           shared logic: Phase 1 cleaning, target, model, ranks, recommendations
├── train_model.py             builds artifacts/ from a raw dataset (optional tuning with --tune)
├── requirements.txt
├── .streamlit/config.toml     theme (blue/white, university-site style)
├── data/college_majors_2026.csv          raw Kaggle data (227,980 rows x 72 columns)
├── sample_data/sample_programs_raw.csv   500 raw rows to try the upload tab
└── artifacts/                 prebuilt model and tables (created by train_model.py)
    ├── model.joblib               random forest pipeline (scikit-learn)
    ├── occupations.csv            132 ranked occupations with k-means zones
    ├── profiles.csv               distinct program profiles scored by the model
    ├── ai_tiers.csv               program counts by AI group x outcome tier x credential x field
    ├── feature_importance.csv
    ├── reference.json             target reference statistics (means, SDs, tertile cuts)
    └── metrics.json               cleaning log, tuning, held-out metrics, statistical tests
```

## Run the demo

Requires Python 3.10 or later.

```bash
cd src/phase4
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. The prebuilt `artifacts/` are included, so the app starts immediately.

## Rebuild the model (optional)

To rebuild the model from the raw data:

```bash
python train_model.py              # about 3 minutes; uses the tuned settings
python train_model.py --tune       # also re-runs the 5-fold grouped-CV grid, about 15 minutes
```

## Use a different dataset

There are two ways to bring in other data.

**1. Retrain the whole product on a new data release.** The file needs the same columns as the Kaggle file:

```bash
python train_model.py --data path/to/new_release.csv
streamlit run app.py
```

**2. Score your own programs without retraining.** Open the **Upload your data** tab and upload a CSV.

| Format | What the app does |
|---|---|
| Raw format (Kaggle columns) | Cleans it with the Phase 1 rules and scores every program. If wage, growth and openings are present, it also reports accuracy, precision, recall, F1 and ROC-AUC on your file. |
| Minimal format (the 9 model inputs) | Scores the programs only. Download the template in the app to see the columns. |

The minimal format's 9 inputs:
- `ai_software_occupation_share`
- `expert_system_occupation_share`
- `ai_tools_max_per_occupation`
- `hot_technologies_mean_per_occupation`
- `linked_occupations_count`
- `cip_family_title`
- `credential_name`
- `occupation_typical_entry_education`
- `institution_control`

The scored file can be downloaded as a CSV. Try it with `sample_data/sample_programs_raw.csv`.

## The four tabs

| Tab | What the user does | What they get |
|---|---|---|
| Check my path | Picks a job, field and credential | Verdict, rank and ladder, wage, growth, openings, AI exposure, model odds, recommended changes, what-if charts by credential and field |
| Explore the market | Filters by zone, AI exposure, minimum wage, or searches | Interactive wage-vs-growth bubble chart, sortable table, AI-exposure-vs-outcome chart filtered by credential and field |
| Upload your data | Uploads a CSV | Cleaning log, scores, distribution and breakdown charts, model evaluation on their data (if outcomes are present), downloadable results |
| About the model | Reads | Model and settings, tuning table, held-out metrics, confusion matrix, feature importance, statistical tests with p-values |

The project is a student course project at the University at Buffalo. It is not an official University at Buffalo website or service.
