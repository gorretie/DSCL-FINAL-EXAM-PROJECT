# DSC8203 Data Science Lifecycle Project

## Project
Health surveillance decision support using Uganda public-health signal records. Access number: **B41629&B38635**.
Stakeholder: a district health surveillance focal person.

## Problem
Predict whether an observed signal should be prioritised as High/Very High risk. The target is derived only
from the observed `Risk Level` values; missing and unknown risk levels are excluded from supervised training.

## Dataset
- `B41629&B38635_raw.csv`: exact source copy supplied for the project.
- `B41629&B38635_clean.csv`: cleaned and feature-engineered dataset.
- `B41629&B38635_text.csv`: linked record-level text summaries derived from the structured fields. These are not
  300 independently sourced natural-language documents; the supplied files contain no such documents.
  Obtain a licensed, genuine text corpus and rerun Part C before claiming full compliance.

## Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --execute --to notebook --inplace notebooks/B41629&B38635_full_project.ipynb
streamlit run app.py
```

Random seed: 42. Collection/analysis date: 8 December 2026.

## Files
- Executed notebook: `notebooks/B41629&B38635_full_project.ipynb`
- Streamlit app: `app.py`
- Trained models: `B41629&B38635_Stat_model.pkl`, `B41629&B38635_ML_model.pkl`, `B41629&B38635_recommended_model.pkl`
- Report: `B41629&B38635_project_report.pdf`
- Presentation: `B41629&B38635_project_presentation.pptx`
- Text models: `B41629&B38635_text_tfidf.pkl`, `B41629&B38635_text_kmeans.pkl`

The source CSV is a locally supplied de-identified operational-style dataset. No credentials or API keys are
included. Text records are derived summaries and contain the Alert ID as a linkage key.
The supplied source was itself named `B41629&B38635_clean.csv`; the `B41629&B38635_raw.csv` file here is only an
unchanged source snapshot and is not evidence of the original pre-cleaning raw dataset. Confirm the
dataset owner/licence and obtain the true raw extract if the course requires it. The second group
member's access number was not supplied, so filenames use B41629&B38635 only and must be renamed for the group.
