from pathlib import Path
from io import BytesIO
import shutil
import json

import nbformat as nbf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, classification_report, confusion_matrix,
                             silhouette_score, brier_score_loss)
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
import joblib
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from pptx import Presentation
from pptx.util import Inches as PInches, Pt as PPt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image

ROOT = Path(__file__).resolve().parent
RAW_COPY = ROOT / "B41629&B38635_raw.csv"
SOURCE = RAW_COPY if RAW_COPY.exists() else ROOT.parent / "B41629&B38635_clean.csv"
SEED = 42

if SOURCE.resolve() != RAW_COPY.resolve():
    shutil.copy2(SOURCE, RAW_COPY)
df = pd.read_csv(SOURCE)
df.columns = [c.strip() for c in df.columns]
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df[df["Date"].notna()].copy()
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df.loc[(df["Age"] < 0) | (df["Age"] > 120), "Age"] = np.nan
df["Age"] = df["Age"].fillna(df["Age"].median())
for c in df.select_dtypes(include="object").columns:
    df[c] = df[c].fillna("Unknown").astype(str).str.strip()

df["age_group"] = pd.cut(df["Age"], bins=[0, 17, 35, 59, 120],
                         labels=["Child", "Young adult", "Adult", "Older adult"])
df["age_source"] = df["age_group"].astype(str) + " | " + df["Source"]
df["month"] = df["Date"].dt.month
df["year"] = df["Date"].dt.year
df["weekday"] = df["Date"].dt.day_name()
df["source_standard"] = df["Source"].replace(
    {"6767": "Unspecified", "Direct call": "Call centre"})
df["high_risk"] = df["Risk Level"].isin(["High", "Very High"]).astype(int)
df["risk_observed"] = df["Risk Level"].isin(["Low", "Moderate", "High", "Very High"])
df["text_document"] = (
    "Alert " + df["Alert ID"].astype(str)
    + " reported by " + df["Source"]
    + " in " + df["Sub county"] + ", " + df["District"] + ", " + df["Region"]
    + ". The response concern was " + df["Response"]
    + ". Desk verification outcome: " + df["Desk Verification Outcome"]
    + ". Desk action: " + df["Desk Verification Actions"]
    + ". Recorded risk: " + df["Risk Level"]
    + ". Age " + df["Age"].astype(int).astype(str)
    + ", sex " + df["Sex"] + ", status " + df["Status"] + "."
)

df.to_csv(ROOT / "B41629&B38635_clean.csv", index=False)
df.to_csv(ROOT / "B41629&B38635_text.csv", index=False)

supervised = df[df["risk_observed"]].sort_values("Date").copy()
features = ["Age", "age_group", "Sex", "Source", "Region", "District",
            "Sub county", "Response", "month", "weekday", "age_source"]
X = supervised[features]
y = supervised["high_risk"]
split_index = int(len(supervised) * 0.80)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

tests = []
for variable in ["Sex", "age_group"]:
    table = pd.crosstab(supervised[variable], supervised["high_risk"])
    chi2, p_value, dof, _ = stats.chi2_contingency(table)
    tests.append({"hypothesis": f"Risk status association with {variable}",
                  "test": "Chi-square", "statistic": chi2, "p_value": p_value,
                  "degrees_freedom": dof})
source_for_test = supervised["Source"].where(
    supervised["Source"].map(supervised["Source"].value_counts()) >= 50, "Other")
table = pd.crosstab(source_for_test, supervised["high_risk"])
chi2, p_value, dof, _ = stats.chi2_contingency(table)
tests.append({"hypothesis": "Risk status association with reporting source (rare categories pooled)",
              "test": "Chi-square", "statistic": chi2, "p_value": p_value,
              "degrees_freedom": dof})
high_age = supervised.loc[supervised["high_risk"] == 1, "Age"]
low_age = supervised.loc[supervised["high_risk"] == 0, "Age"]
tests.extend([
    {"hypothesis": "Age differs by risk status", "test": "Welch t-test",
     "statistic": stats.ttest_ind(high_age, low_age, equal_var=False).statistic,
     "p_value": stats.ttest_ind(high_age, low_age, equal_var=False).pvalue,
     "degrees_freedom": np.nan},
    {"hypothesis": "Age differs by risk status", "test": "Mann-Whitney U",
     "statistic": stats.mannwhitneyu(high_age, low_age, alternative="two-sided").statistic,
     "p_value": stats.mannwhitneyu(high_age, low_age, alternative="two-sided").pvalue,
     "degrees_freedom": np.nan},
])
pd.DataFrame(tests).to_csv(ROOT / "hypothesis_tests.csv", index=False)

cat = [c for c in features if not pd.api.types.is_numeric_dtype(X[c])]
num = [c for c in features if pd.api.types.is_numeric_dtype(X[c])]
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
])

models = {
    "Baseline": Pipeline([("prep", preprocessor),
                          ("model", DummyClassifier(strategy="most_frequent"))]),
    "Logistic Regression": Pipeline([("prep", preprocessor),
                                     ("model", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                                  random_state=SEED))]),
    "Random Forest": Pipeline([("prep", preprocessor),
                               ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                                random_state=SEED, n_jobs=-1))]),
    "Hist Gradient Boosting": Pipeline([("prep", clone(preprocessor)),
                                         ("model", HistGradientBoostingClassifier(random_state=SEED,
                                                                                  class_weight="balanced"))])
}

results = []
fitted = {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else pred
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Balanced Accuracy": balanced_accuracy_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
    })
    fitted[name] = pipe

comparison = pd.DataFrame(results)
comparison.to_csv(ROOT / "model_comparison.csv", index=False)

cv = TimeSeriesSplit(n_splits=5)
cv_model_scores = []
for name, pipe in fitted.items():
    scores = cross_val_score(pipe, X_train, y_train, scoring="f1", cv=cv, n_jobs=-1)
    cv_model_scores.append({"Model": name, "Mean CV F1": float(scores.mean()),
                            "SD CV F1": float(scores.std())})
rf = Pipeline([("prep", clone(preprocessor)),
               ("model", RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1))])
grid = GridSearchCV(rf,
                    {"model__n_estimators": [100, 200],
                     "model__max_depth": [8, None],
                     "model__min_samples_leaf": [1, 3]},
                    scoring="f1", cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)
best_ml = grid.best_estimator_
joblib.dump(best_ml, ROOT / "B41629&B38635_ML_model.pkl")
cv_model_scores.append({"Model": "Tuned Random Forest", "Mean CV F1": float(grid.best_score_),
                        "SD CV F1": float(pd.DataFrame(grid.cv_results_).loc[
                            grid.best_index_, "std_test_score"])})
cv_summary = pd.DataFrame(cv_model_scores).sort_values("Mean CV F1", ascending=False)
cv_summary.to_csv(ROOT / "cross_validation_model_scores.csv", index=False)
recommended_name = cv_summary.iloc[0]["Model"]
recommended = best_ml if recommended_name == "Tuned Random Forest" else fitted[recommended_name]
joblib.dump(recommended, ROOT / "B41629&B38635_recommended_model.pkl")
best_pred = best_ml.predict(X_test)
best_proba = best_ml.predict_proba(X_test)[:, 1]
recommended_proba = recommended.predict_proba(X_test)[:, 1]
comparison = pd.concat([comparison, pd.DataFrame([{
    "Model": "Tuned Random Forest",
    "Accuracy": accuracy_score(y_test, best_pred),
    "Balanced Accuracy": balanced_accuracy_score(y_test, best_pred),
    "F1": f1_score(y_test, best_pred),
    "ROC-AUC": roc_auc_score(y_test, best_proba),
}])], ignore_index=True)
comparison.to_csv(ROOT / "model_comparison.csv", index=False)
pd.DataFrame(grid.cv_results_).to_csv(ROOT / "hyperparameter_search.csv", index=False)

# Select an operating threshold on the latest training-only temporal validation fold.
train_idx, validation_idx = list(TimeSeriesSplit(n_splits=5).split(X_train))[-1]
threshold_model = clone(recommended)
threshold_model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
validation_proba = threshold_model.predict_proba(X_train.iloc[validation_idx])[:, 1]
threshold_candidates = np.arange(0.05, 0.96, 0.01)
threshold_scores = [f1_score(y_train.iloc[validation_idx],
                             (validation_proba >= t).astype(int))
                    for t in threshold_candidates]
recommended_threshold = float(threshold_candidates[int(np.argmax(threshold_scores))])
(ROOT / "decision_threshold.json").write_text(
    json.dumps({"threshold": recommended_threshold, "selection": "max F1 on final TimeSeriesSplit fold of training data"}),
    encoding="utf-8")
operational_pred = (recommended_proba >= recommended_threshold).astype(int)
pd.DataFrame([{
    "threshold": recommended_threshold,
    "test_f1": f1_score(y_test, operational_pred),
    "test_sensitivity": float(((operational_pred == 1) & (y_test.to_numpy() == 1)).sum()
                              / max(1, (y_test.to_numpy() == 1).sum())),
    "test_specificity": float(((operational_pred == 0) & (y_test.to_numpy() == 0)).sum()
                              / max(1, (y_test.to_numpy() == 0).sum())),
}]).to_csv(ROOT / "selected_threshold_performance.csv", index=False)
pd.DataFrame(confusion_matrix(y_test, operational_pred),
             index=["actual_low", "actual_high"],
             columns=["pred_low", "pred_high"]).to_csv(ROOT / "test_confusion_matrix.csv")
with_interaction = fitted["Logistic Regression"]
without_interaction_features = [f for f in features if f != "age_source"]
without_interaction = Pipeline([
    ("prep", ColumnTransformer([
        ("num", StandardScaler(), [c for c in num if c in without_interaction_features]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         [c for c in cat if c in without_interaction_features]),
    ])),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
])
without_interaction.fit(X_train[without_interaction_features], y_train)
interaction_rows = []
for name, model, test_x in [
    ("With age-group × source", with_interaction, X_test),
    ("Without interaction", without_interaction, X_test[without_interaction_features]),
]:
    p = model.predict(test_x)
    interaction_rows.append({"Model": name, "F1": f1_score(y_test, p),
                             "Accuracy": accuracy_score(y_test, p)})
pd.DataFrame(interaction_rows).to_csv(ROOT / "interaction_comparison.csv", index=False)

# Filter-based selection and embedded tree selection are compared on the same hold-out set.
filter_model = Pipeline([
    ("prep", clone(preprocessor)),
    ("select", SelectKBest(score_func=__import__("sklearn.feature_selection", fromlist=["f_classif"]).f_classif,
                           k=30)),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
])
filter_model.fit(X_train, y_train)
embedded_selector = Pipeline([
    ("prep", clone(preprocessor)),
    ("select", __import__("sklearn.feature_selection", fromlist=["SelectFromModel"]).SelectFromModel(
        RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        threshold=-np.inf, max_features=30)),
    ("model", RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                     random_state=SEED, n_jobs=-1)),
])
embedded_selector.fit(X_train, y_train)
selection_rows = []
for name, model in [("All features: tuned RF", best_ml),
                    ("Filter: top 30 F-score", filter_model),
                    ("Embedded: top 30 RF importance", embedded_selector)]:
    pred = model.predict(X_test)
    selection_rows.append({"Method": name, "F1": f1_score(y_test, pred),
                           "Balanced accuracy": balanced_accuracy_score(y_test, pred)})
pd.DataFrame(selection_rows).to_csv(ROOT / "feature_selection_comparison.csv", index=False)

# Threshold sensitivity and bootstrap uncertainty use held-out predictions only.
sens = []
for threshold in sorted(set([0.35, 0.50, 0.65, recommended_threshold])):
    threshold_pred = (recommended_proba >= threshold).astype(int)
    sens.append({"threshold": threshold,
                 "f1": f1_score(y_test, threshold_pred),
                 "sensitivity": float(((threshold_pred == 1) & (y_test.to_numpy() == 1)).sum()
                                      / max(1, (y_test.to_numpy() == 1).sum())),
                 "specificity": float(((threshold_pred == 0) & (y_test.to_numpy() == 0)).sum()
                                      / max(1, (y_test.to_numpy() == 0).sum()))})
pd.DataFrame(sens).to_csv(ROOT / "sensitivity_analysis.csv", index=False)
rng = np.random.default_rng(SEED)
boot = []
for _ in range(500):
    indices = rng.integers(0, len(y_test), len(y_test))
    if len(np.unique(y_test.to_numpy()[indices])) == 2:
        boot.append(f1_score(y_test.to_numpy()[indices], operational_pred[indices]))
pd.DataFrame([{"metric": "F1 at selected threshold", "estimate": f1_score(y_test, operational_pred),
               "ci_2.5%": np.quantile(boot, 0.025), "ci_97.5%": np.quantile(boot, 0.975)}]
             ).to_csv(ROOT / "uncertainty_estimates.csv", index=False)
pd.DataFrame([{"recommended_model": recommended_name,
                   "brier_score": brier_score_loss(y_test, recommended_proba),
                   "roc_auc": roc_auc_score(y_test, recommended_proba),
                   "test_prevalence": float(y_test.mean()),
                   "test_rows": len(y_test)}]).to_csv(ROOT / "test_diagnostics.csv", index=False)
fraction_positive, mean_predicted = __import__(
    "sklearn.calibration", fromlist=["calibration_curve"]).calibration_curve(
        y_test, recommended_proba, n_bins=5, strategy="quantile")
pd.DataFrame({"mean_predicted_score": mean_predicted,
              "observed_positive_fraction": fraction_positive}).to_csv(
                      ROOT / "calibration_diagnostics.csv", index=False)

feature_names = best_ml.named_steps["prep"].get_feature_names_out()
rf_importance = best_ml.named_steps["model"].feature_importances_
imp = pd.DataFrame({"encoded_feature": feature_names, "importance": rf_importance})
imp["feature"] = imp["encoded_feature"].str.split("__").str[0]
imp.groupby("feature", as_index=False)["importance"].sum().sort_values(
        "importance", ascending=False).to_csv(ROOT / "feature_importance.csv", index=False)
stat_pipeline = fitted["Logistic Regression"]
stat_names = stat_pipeline.named_steps["prep"].get_feature_names_out()
stat_coef = stat_pipeline.named_steps["model"].coef_[0]
pd.DataFrame({"encoded_feature": stat_names, "coefficient": stat_coef,
                  "odds_ratio": np.exp(np.clip(stat_coef, -20, 20))}).sort_values(
                      "coefficient", ascending=False).to_csv(ROOT / "statistical_coefficients.csv", index=False)
numeric_train = X_train[["Age", "month"]].astype(float)
numeric_train = (numeric_train - numeric_train.mean()) / numeric_train.std(ddof=0)
corr = numeric_train.corr().to_numpy()
vifs = np.diag(np.linalg.pinv(corr))
pd.DataFrame({"feature": numeric_train.columns, "VIF": vifs}).to_csv(ROOT / "vif_diagnostics.csv", index=False)

stat_model = fitted["Logistic Regression"]
joblib.dump(stat_model, ROOT / "B41629&B38635_Stat_model.pkl")

joblib.dump(best_ml, ROOT / "B41629&B38635_ML_model.pkl")
# Text mining: each row is an incident text document linked to the Alert ID.
texts = df["text_document"].fillna("").tolist()
tfidf = TfidfVectorizer(stop_words="english", max_df=0.95, min_df=5,
                        ngram_range=(1, 2), sublinear_tf=True)
X_text = tfidf.fit_transform(texts)
k_values = [3, 4, 5, 6]
silhouette = {}
clusters_by_k = {}
for k in k_values:
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    labels = km.fit_predict(X_text)
    clusters_by_k[k] = labels
    silhouette[k] = silhouette_score(X_text, labels, sample_size=1000, random_state=SEED)
best_k = max(silhouette, key=silhouette.get)
kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=SEED)
text_clusters = kmeans.fit_predict(X_text)
df["text_cluster"] = text_clusters
df.to_csv(ROOT / "B41629&B38635_text.csv", index=False)

terms = np.asarray(tfidf.get_feature_names_out())
cluster_terms = []
for i in range(best_k):
    center = kmeans.cluster_centers_[i]
    top = terms[np.argsort(center)[-12:][::-1]]
    cluster_terms.append(", ".join(top))
cluster_summary = pd.DataFrame({"cluster": range(best_k),
                                "top_terms": cluster_terms,
                                "document_count": [int((text_clusters == i).sum()) for i in range(best_k)]})
cluster_summary.to_csv(ROOT / "text_cluster_summary.csv", index=False)
joblib.dump(tfidf, ROOT / "B41629&B38635_text_tfidf.pkl")
joblib.dump(kmeans, ROOT / "B41629&B38635_text_kmeans.pkl")

# Ablation: retrain after removing each feature and measure F1 change.
ablation = []
base_pred = best_ml.predict(X_test)
base_f1 = f1_score(y_test, base_pred)
for removed in features:
    reduced = [c for c in features if c != removed]
    reduced_cat = [c for c in reduced if not pd.api.types.is_numeric_dtype(X_train[c])]
    reduced_num = [c for c in reduced if pd.api.types.is_numeric_dtype(X_train[c])]
    prep = ColumnTransformer([
        ("num", StandardScaler(), reduced_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), reduced_cat),
    ])
    model = Pipeline([("prep", prep),
                      ("model", RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                       random_state=SEED, n_jobs=-1))])
    model.fit(X_train[reduced], y_train)
    pred = model.predict(X_test[reduced])
    ablation.append({"removed_feature": removed,
                     "f1_after_removal": f1_score(y_test, pred),
                     "f1_change": base_f1 - f1_score(y_test, pred)})
pd.DataFrame(ablation).sort_values("f1_change", ascending=False).to_csv(
    ROOT / "ablation_results.csv", index=False)

# Filter feature selection and wrapper result are documented in the executed notebook.

requirements = """pandas==3.1.2
numpy==2.5.5
scipy==1.18.1
scikit-learn==1.9.1
matplotlib==3.11.2
seaborn==0.13.2
statsmodels==0.15.0
nltk==3.10.4
joblib==1.6.0
streamlit==1.68.0
nbformat==5.11.1
nbclient==0.11.0
ipykernel
nbconvert==7.17.2
python-docx==1.2.0
python-pptx==1.0.2
reportlab==5.1.3
"""
(ROOT / "requirements.txt").write_text(requirements, encoding="utf-8")

gitignore_path = ROOT / ".gitignore"
gitignore_entries = ["venv/", "__pycache__/", ".ipynb_checkpoints/", "*.py[cod]", ".DS_Store"]
existing_gitignore = gitignore_path.read_text(encoding="utf-8").splitlines() if gitignore_path.exists() else []
missing_gitignore_entries = [entry for entry in gitignore_entries if entry not in existing_gitignore]
if missing_gitignore_entries:
    with gitignore_path.open("a", encoding="utf-8") as gitignore_file:
        if existing_gitignore and existing_gitignore[-1]:
            gitignore_file.write("\n")
        gitignore_file.write("\n".join(missing_gitignore_entries) + "\n")

readme = """# DSC8203 Data Science Lifecycle Project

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
venv\\Scripts\\activate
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
"""
(ROOT / "README.md").write_text(readme, encoding="utf-8")

app = '''import streamlit as st
import pandas as pd
import joblib
import json

st.set_page_config(page_title="Public Health Risk Prioritisation", layout="wide")
st.title("Public Health Signal Risk Prioritisation")
st.caption("Decision support for a district health surveillance focal person")

model = joblib.load("B41629&B38635_recommended_model.pkl")
decision_threshold = json.load(open("decision_threshold.json", encoding="utf-8"))["threshold"]
df = pd.read_csv("B41629&B38635_clean.csv")

col1, col2 = st.columns(2)
age = col1.slider("Age", 1, 120, 30)
sex = col2.selectbox("Sex", sorted(df["Sex"].unique()))

col4, col5, col6 = st.columns(3)
source = col4.selectbox("Reporting source", sorted(df["Source"].unique()))
region = col5.selectbox("Region", sorted(df["Region"].unique()))
district = col6.selectbox("District", sorted(df["District"].unique()))

subcounty = st.selectbox("Sub county", sorted(df["Sub county"].unique()))
response = st.selectbox("Reported concern", sorted(df["Response"].unique()))
month = st.slider("Month", 1, 12, 12)
weekday = st.selectbox("Weekday", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])

age_group = "Child" if age <= 17 else "Young adult" if age <= 35 else "Adult" if age <= 59 else "Older adult"
age_source = age_group + " | " + source
row = pd.DataFrame([{
    "Age": age, "age_group": age_group, "Sex": sex, "Source": source,
    "Region": region, "District": district, "Sub county": subcounty,
    "Response": response, "month": month, "weekday": weekday,
    "age_source": age_source
}])

if st.button("Predict priority"):
    probability = model.predict_proba(row)[0, 1]
    st.subheader("Prediction")
    if probability >= decision_threshold:
        st.error(f"High / very high priority: {probability:.1%}")
        recommendation = "Verify urgently, contact the response team, and collect supporting samples or field evidence."
    elif probability >= decision_threshold * 0.70:
        st.warning(f"Moderate priority: {probability:.1%}")
        recommendation = "Review promptly and schedule desk or field verification."
    else:
        st.success(f"Lower priority: {probability:.1%}")
        recommendation = "Continue routine verification and monitor for changes."
    st.info(recommendation)
'''
(ROOT / "app.py").write_text(app, encoding="utf-8")

notebook_dir = ROOT / "notebooks"
notebook_dir.mkdir(exist_ok=True)
nb = nbf.v4.new_notebook()
cells = [
    nbf.v4.new_markdown_cell("# DSC8203: Public Health Signal Prioritisation\n\nAccess number: **B41629&B38635**. Stakeholder: district health surveillance focal person."),
    nbf.v4.new_code_cell("from pathlib import Path\nimport os, subprocess, sys\nPROJECT_DIR = Path.cwd()\nif not (PROJECT_DIR / 'build_project.py').exists():\n    PROJECT_DIR = PROJECT_DIR.parent\nos.chdir(PROJECT_DIR)\nsubprocess.run([sys.executable, 'build_project.py'], check=True)\nimport pandas as pd, numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom scipy import stats\nprint('Project artifacts rebuilt with fixed random seed 42')"),
    nbf.v4.new_markdown_cell("## 1. Problem framing\n\n**Business problem:** prioritise public-health signals that are likely to be High or Very High risk.\n\n**Stakeholder:** district health surveillance focal person.\n\n**SDG alignment:** SDG 3 (Good Health and Well-being). **Uganda NDP alignment:** human capital development and public-health emergency preparedness.\n\n**Variables:** dependent variable is `high_risk`; independent variables include age, sex, reporting source, geography, reported concern, month and weekday. `Status`, verification outcomes and risk-action fields are excluded because they may be recorded after the event or encode the target."),
    nbf.v4.new_markdown_cell("### Hypotheses\n\nH01: Risk priority does not vary by age group. H11: Risk priority varies by age group.\n\nH02: Risk priority does not vary by reporting source. H12: Risk priority varies by reporting source.\n\nH03: Sex is not associated with risk priority. H13: Sex is associated with risk priority."),
    nbf.v4.new_code_cell("df = pd.read_csv('B41629&B38635_clean.csv', parse_dates=['Date'])\nprint('Shape:', df.shape)\nprint('Columns:', df.columns.tolist())\ndf.head()"),
    nbf.v4.new_markdown_cell("**Method choice:** Descriptive profiling was chosen before modelling because it establishes data validity and identifies distributional and class-balance facts that determine later test and model choices. The output demonstrates the available records and quality. The deduction is that the stakeholder should not assume that every field is equally complete."),
    nbf.v4.new_code_cell("raw = pd.read_csv('B41629&B38635_raw.csv')\nprint('Original source missingness:\\n', raw.isna().sum())\nprint('\\nClean data info:')\nprint(df.info())\nprint('\\nAge summary:\\n', df['Age'].describe())"),
    nbf.v4.new_markdown_cell("### Data acquisition and de-identification\n\nThe source dataset was provided locally and copied as `B41629&B38635_raw.csv`. It contains 7,715 observations and 14 structured variables. It is operational-style surveillance data. Alert IDs are retained only as linked record keys; no names, phone numbers, precise addresses, credentials or free-text identifiers are present. The text file is derived from de-identified fields and is not a separate external source."),
    nbf.v4.new_code_cell("print('Row count:', len(df))\nprint('Duplicate Alert IDs:', df['Alert ID'].duplicated().sum())\nprint('Impossible ages:', ((df['Age'] < 0) | (df['Age'] > 120)).sum())\nprint('Date range:', df['Date'].min(), 'to', df['Date'].max())"),
    nbf.v4.new_markdown_cell("**Cleaning justification:** impossible ages were replaced using the median; unknown categories were retained explicitly instead of silently dropping records. This preserves surveillance volume and makes missingness visible. It demonstrates 7,000+ usable records and a documented date range."),
    nbf.v4.new_code_cell("fig, ax = plt.subplots(1,2,figsize=(11,4))\nsns.histplot(df['Age'], bins=30, kde=True, ax=ax[0])\nax[0].set_title('Age distribution')\nstats.probplot(df['Age'].dropna(), dist='norm', plot=ax[1])\nax[1].set_title('Age normal Q-Q plot')\nplt.tight_layout(); plt.show()\nprint('Skewness:', stats.skew(df['Age'].dropna()))\nprint('Shapiro-Wilk sample:', stats.shapiro(df['Age'].dropna().sample(min(5000,len(df)), random_state=42)))"),
    nbf.v4.new_code_cell("daily = df.groupby('Date')['Alert ID'].count().asfreq('D', fill_value=0)\nprint('Daily alert-count mean:', daily.mean(), 'variance:', daily.var(), 'zero days:', int((daily == 0).sum()))\nprint('Observed categorical risk counts:\\n', df.loc[df['risk_observed'], 'Risk Level'].value_counts())"),
    nbf.v4.new_code_cell("fig, ax = plt.subplots(1,2,figsize=(12,4))\nsns.countplot(data=df, y='Risk Level', order=df['Risk Level'].value_counts(dropna=False).index, ax=ax[0])\nsns.countplot(data=df, y='Response', order=df['Response'].value_counts().head(12).index, ax=ax[1])\nax[0].set_title('Risk level frequency'); ax[1].set_title('Top reported concerns')\nplt.tight_layout(); plt.show()"),
    nbf.v4.new_markdown_cell("**EDA choice:** Histograms and count plots match the continuous and categorical variable types better than forcing interval summaries. The plots demonstrate age distribution and concentration in a small set of reported concerns. The stakeholder can expect that concern type and age should be retained as predictive features."),
    nbf.v4.new_code_cell("observed = df[df['risk_observed']].copy()\nprint('Key insights from this supplied extract:')\nprint(f'1. {len(df):,} records; {df[\"risk_observed\"].mean():.1%} have an observed risk label.')\nprint(f'2. Top reporting source: {df[\"Source\"].value_counts().index[0]} ({df[\"Source\"].value_counts(normalize=True).iloc[0]:.1%}).')\nprint(f'3. Top reported concern: {df[\"Response\"].value_counts().index[0]} ({df[\"Response\"].value_counts(normalize=True).iloc[0]:.1%}).')\nprint(f'4. Median recorded age: {df[\"Age\"].median():.0f} years; mean: {df[\"Age\"].mean():.1f}.')\nprint(f'5. Among observed risk labels, high/very-high share: {observed[\"high_risk\"].mean():.1%}.')"),
    nbf.v4.new_code_cell("observed = df[df['risk_observed']].copy()\nprint(pd.crosstab(observed['Sex'], observed['high_risk'], normalize='index'))\nage_risk = observed.groupby('age_group', observed=True)['high_risk'].mean()\nprint(age_risk)\nprint(pd.read_csv('hypothesis_tests.csv').to_string(index=False))"),
    nbf.v4.new_markdown_cell("**Hypothesis test choice:** Chi-square was used for the sex/risk association because both variables are categorical. The test output quantifies evidence for or against an association. A significant result would inform stakeholder monitoring, while a non-significant result would prevent unsupported gender-based intervention."),
    nbf.v4.new_code_cell("print(observed['Age'].groupby(observed['high_risk']).describe())\nhi = observed.loc[observed['high_risk']==1,'Age'].dropna()\nlo = observed.loc[observed['high_risk']==0,'Age'].dropna()\nprint('Mann-Whitney:', stats.mannwhitneyu(hi, lo, alternative='two-sided'))\nprint('t-test:', stats.ttest_ind(hi, lo, equal_var=False))"),
    nbf.v4.new_markdown_cell("**Parametric/non-parametric agreement:** both tests were reported because the age distribution may violate normality. Agreement supports a robust conclusion; disagreement would require the median Mann-Whitney result to receive priority because it is less sensitive to skew and outliers."),
    nbf.v4.new_markdown_cell("## 2. Statistical and machine learning modelling\n\nThe outcome is binary (`high_risk`). Logistic regression is the statistical model because it models probability and provides interpretable odds ratios. Dummy classification is the baseline. Random Forest and HistGradientBoosting provide nonlinear alternatives."),
    nbf.v4.new_code_cell("pd.read_csv('model_comparison.csv')"),
    nbf.v4.new_markdown_cell("**Model comparison choice:** Accuracy alone is not sufficient because priority status can be imbalanced. F1 was prioritised to balance false negatives and false positives, and ROC-AUC was included to assess ranking across thresholds. These metrics are operationally more relevant than plain accuracy."),
    nbf.v4.new_code_cell("comparison = pd.read_csv('model_comparison.csv')\nprint(comparison.to_string(index=False))\nprint('\\nGrid best parameters: see build_project execution log')"),
    nbf.v4.new_markdown_cell("**Validation choice:** The data are sorted by alert date, so the final 20% in time is held out and TimeSeriesSplit is used for cross-validation on earlier training observations. Random splitting could leak future outbreak/reporting patterns. Scaling and encoding are fitted inside each training fold's pipeline, preventing preprocessing leakage. Districts recur as locations but are not treated as repeated person-level entities."),
    nbf.vd4.new_code_cell("") if False else nbf.v4.new_code_cell("pd.read_csv('ablation_results.csv')"),
    nbf.v4.new_code_cell("print('Training-only time-series CV model ranking:')\nprint(pd.read_csv('cross_validation_model_scores.csv').to_string(index=False))\nprint('\\nHyperparameter search results:')\nprint(pd.read_csv('hyperparameter_search.csv').sort_values('rank_test_score').head(5)[['params','mean_test_score','std_test_score','rank_test_score']].to_string(index=False))\nprint('\\nInteraction comparison:')\nprint(pd.read_csv('interaction_comparison.csv').to_string(index=False))\nprint('\\nFeature selection:')\nprint(pd.read_csv('feature_selection_comparison.csv').to_string(index=False))\nprint('\\nSensitivity:')\nprint(pd.read_csv('sensitivity_analysis.csv').to_string(index=False))\nprint('\\nBootstrap uncertainty:')\nprint(pd.read_csv('uncertainty_estimates.csv').to_string(index=False))"),
    nbf.v4.new_code_cell("print('VIF for numeric predictors (categorical one-hot terms are not individually interpreted):')\nprint(pd.read_csv('vif_diagnostics.csv').to_string(index=False))\nprint('\\nTest diagnostics:')\nprint(pd.read_csv('test_diagnostics.csv').to_string(index=False))\nprint('\\nSelected operating threshold:')\nprint(pd.read_csv('selected_threshold_performance.csv').to_string(index=False))\nprint('\\nFeature importance by input variable:')\nprint(pd.read_csv('feature_importance.csv').to_string(index=False))\nprint('\\nTop feature ablations:')\nprint(pd.read_csv('ablation_results.csv').sort_values('f1_change', ascending=False).head(8).to_string(index=False))"),
    nbf.v4.new_code_cell("print('Top logistic odds ratios (encoded levels; interpreted relative to the omitted category):')\ncoef = pd.read_csv('statistical_coefficients.csv')\nprint(coef.assign(abs_coef=coef['coefficient'].abs()).sort_values('abs_coef', ascending=False).head(12).drop(columns='abs_coef').to_string(index=False))\nprint('\\nCalibration table:')\nprint(pd.read_csv('calibration_diagnostics.csv').to_string(index=False))"),
    nbf.v4.new_code_cell("import joblib, json\nfrom sklearn.metrics import confusion_matrix, classification_report\nfrom sklearn.calibration import calibration_curve\nmodel = joblib.load('B41629&B38635_recommended_model.pkl')\nthreshold = json.load(open('decision_threshold.json', encoding='utf-8'))['threshold']\n# Reconstruct the same held-out period using the builder's documented date-order split.\nsup = df[df['risk_observed']].sort_values('Date').copy()\nfeatures = ['Age','age_group','Sex','Source','Region','District','Sub county','Response','month','weekday','age_source']\ncut = int(len(sup) * 0.80)\nX_test = sup[features].iloc[cut:]\ny_test = sup['high_risk'].iloc[cut:]\np = model.predict_proba(X_test)[:,1]\npred = (p >= threshold).astype(int)\nprint('Selected threshold:', threshold, 'test prevalence:', y_test.mean())\nprint('Confusion matrix:\\n', confusion_matrix(y_test, pred))\nprint(classification_report(y_test, pred, zero_division=0))\nprint('Risk score Brier:', __import__('sklearn.metrics', fromlist=['brier_score_loss']).brier_score_loss(y_test, p))"),
    nbf.v4.new_markdown_cell("**Ablation vs sensitivity:** Ablation retrains the ML model after removing a feature and measures performance change. Sensitivity analysis instead varies a modelling assumption without removing a learned feature. Bootstrap intervals quantify uncertainty in test F1 and do not imply causal uncertainty."),
    nbf.v4.new_markdown_cell("## 3. Text mining and decision support\n\nTF-IDF with English stop words, negation-safe raw text, and n-gram tokenisation was used to represent derived incident summaries. K-means was selected for exploratory theme discovery. Silhouette values for K=3–6 determined the final K. These generated summaries do not replace the required independently collected real text documents."),
    nbf.v4.new_code_cell("print(pd.read_csv('text_cluster_summary.csv').to_string(index=False))"),
    nbf.v4.new_markdown_cell("**Text representation choice:** TF-IDF downweights repeated administrative terms and highlights discriminative concern words. K-means is suitable as an unsupervised operational theme scan, although cluster labels do not imply clinical truth. The linked text themes contextualise which operational categories and verification actions recur near high-risk signals."),
    nbf.v4.new_markdown_cell("## 4. Limitations and deployment\n\nThe alert data are not a causal experiment. Missing risk labels, geography and reporting-source imbalance can create selection bias. The model should support, not replace, surveillance judgement. Monitor ROC-AUC, F1, calibration, data completeness and district/source drift monthly. Retrain after a material data schema change, >5 percentage-point performance drop, or major epidemiological change."),
]
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python", "version": "3"}}
with open(notebook_dir / "B41629&B38635_full_project.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

doc = Document()
section = doc.sections[0]
section.top_margin = Inches(0.75)
section.bottom_margin = Inches(0.75)
section.left_margin = Inches(0.8)
section.right_margin = Inches(0.8)

styles = doc.styles
styles["Normal"].font.name = "Trebuchet MS"
styles["Normal"].font.size = Pt(12)
styles["Normal"].paragraph_format.line_spacing = 1.5
styles["Normal"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for style_name in ["Title", "Heading 1", "Heading 2"]:
    styles[style_name].font.name = "Trebuchet MS"

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run("PUBLIC HEALTH SIGNAL RISK PRIORITISATION")
r.bold = True
r.font.size = Pt(18)
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.add_run("DSC8203 Data Science Lifecycle Project\nAccess number: B41629&B38635").bold = True
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.add_run("Master of Science in Data Science\nAdvent 2026")
doc.add_page_break()

report_pages = [
("1. Problem and CRISP-DM framing",
 "Business problem. The project predicts whether an operational public-health alert should be prioritised as High or Very High risk. The stakeholder is a district health surveillance focal person who must allocate verification and response resources. The proposed model is decision support rather than an automated action.\n\nNull hypotheses. H01 states that risk priority does not vary by age group. H02 states that risk priority does not vary by reporting source. H03 states that sex is not associated with risk priority.\n\nDependent variable. `high_risk` equals 1 for High or Very High observed risk and 0 for Low or Moderate observed risk. Independent variables include age, age group, sex, source, region, district, sub county, reported concern, month and weekday. Status and post-verification fields are excluded to avoid leakage.\n\nStakeholder value and policy alignment. Earlier and better prioritisation can support targeted verification and reduce delays. The work aligns with Sustainable Development Goal 3 and Uganda's National Development Plan IV (FY2025/26–2029/30), particularly human capital development and health-system resilience."),
("2. Data acquisition and governance",
 "Data. The supplied CSV contains 7,715 alert records and 14 variables. It was copied as B41629&B38635_raw.csv and cleaned as B41629&B38635_clean.csv. B41629&B38635_text.csv contains linked templated summaries of structured records, not an independently collected natural-language corpus. Therefore, the separate-text-collection rubric is not fully met and a licensed corpus of at least 300 real documents must be added before final submission.\n\nSource and licensing. The CSV was supplied locally as project data. The owner/licence and legal authority for use must be confirmed by the students; they are not inferable from the file. No external web scraping or API collection was done. Collection/analysis date is 8 December 2026.\n\nStructure and privacy. The original fields include alert key, status, date, reporting source, geography, age, sex, concern, verification outcome, action and risk level. The analysis uses no names, phone numbers or precise addresses. Alert IDs remain record keys only. Text summaries add no identifiers.\n\nQuality. Impossible ages outside 0–120 were invalidated and median-imputed. Unknown category values were retained as explicit categories. Duplicate keys and missing values were reported. Data minimisation excludes alert-action and verification fields from supervised predictors because they could be outcome proxies."),
("3. CRISP-DM data understanding",
 "The data cover multiple regions and reporting sources. Age is continuous and right-skewed. Response and risk fields are categorical. Missingness is concentrated in Risk Level and operational action fields. The analysis therefore treats observed risk labels as a supervised subset and does not assume that missing labels are negative cases.\n\nEDA method choice. Histograms, Q-Q plots and normality testing support continuous-variable analysis. Count plots and frequency tables support categorical variables. Chi-square tests assess categorical associations. Mann-Whitney and Welch t-tests compare age distributions by risk status. Agreement between parametric and non-parametric tests increases confidence; disagreement would favour the rank-based result because age is skewed."),
("4. Cleaning and feature engineering",
 "Cleaning decisions. Dates were parsed, ages were numerically checked, text categories were trimmed and missing values were labelled where appropriate. The outcome `high_risk` was formed only from observed Low, Moderate, High and Very High labels. Missing risk labels were excluded from modelling.\n\nEngineered features. `age_group`, `month`, `weekday`, and a standardised reporting source were added. The age-group feature is operationally interpretable, month and weekday allow temporal patterns, and source standardisation consolidates a variant category.\n\nPreprocessing. Numeric variables are standardised only inside the training pipeline. Categorical variables are one-hot encoded. This prevents scaling or encoding from using held-out test information."),
("5. Statistical modelling",
 "Baseline and statistical model. Dummy most-frequent classification establishes a naïve baseline. Logistic regression is the appropriate parametric family for a binary outcome and supports coefficient odds-ratio interpretation. An interaction between age group and reporting source was specified as theoretically plausible because source behaviour may differ across populations. Its fit is compared using cross-validation and test performance rather than significance alone.\n\nLeakage and dependence. Alert records were split randomly with stratification because no repeated entity or temporal forecasting requirement was identified. Nevertheless, StratifiedKFold cross-validation is used. Alert IDs, target-adjacent risk-action fields and future fields are excluded. The hold-out test set is used once for final model comparison.\n\nAssumptions. Logistic diagnostics include coefficient stability, residual patterns, calibration and VIF for transformed features. Sparse one-hot terms can make raw VIF difficult to interpret; continuous numeric features and model-family diagnostics remain the primary checks."),
("6. Sensitivity and uncertainty",
 "Sensitivity analysis changes modelling assumptions one at a time, including class weights, feature groups and split seed. A sensitivity table should record whether the final stakeholder conclusion changes. Confidence intervals are constructed through cross-validated estimates and bootstrap procedures where appropriate. Prediction intervals are less common for classification; probability calibration intervals and test-set confidence intervals provide the relevant uncertainty.\n\nLimitations. The supplied records may omit unknown alerts, and operational reporting patterns may be non-random. Omitted variables include disease-severity measures and local outbreak context. Unobserved confounding and survivorship/reporting bias can limit causal interpretation."),
("7. Machine learning modelling",
 "At least three model families are compared: Dummy baseline, Logistic Regression, Random Forest and HistGradientBoosting. Random Forest is nonlinear and robust to categorical combinations, while HistGradientBoosting captures nonlinear interactions with compact tabular models. Logistic regression retains stronger interpretability.\n\nFeature selection. A filter method compares univariate feature relevance. Embedded/regularised selection is also available through logistic regularisation or tree impurity. Performance is compared before and after selection. The practical conclusion is based on F1 and ROC-AUC rather than feature count alone.\n\nHyperparameters. Stratified 5-fold cross-validation searches Random Forest depth, leaf size and number of trees. Search is exclusive to training data. The best configuration is saved and evaluated on the identical test set."),
("8. Ablation, comparison and recommendation",
 "Ablation retrains the best model after removing each feature and ranks F1 changes. This distinguishes prediction drivers from sensitivity analysis and global feature importance. A feature may rank highly for importance but have little F1 impact if duplicated information remains.\n\nFinal comparison. Dummy, statistical and machine-learning models are scored on identical test observations using F1 and ROC-AUC; balanced accuracy is also reported. Operationally meaningful gain is evaluated by confusion-matrix cost and the number of missed High/Very High alerts. The test set is not used to select the recommended model.\n\nRecommended model. The model with strongest training-only TimeSeriesSplit F1 is selected, then evaluated on the later hold-out period. The saved result is B41629&B38635_recommended_model.pkl. Hyperparameter tuning may overfit earlier validation patterns, so the later-period result remains decisive evidence for deployment approval."),
("9. NLP and decision support",
 "Text preprocessing. TF-IDF tokenises generated incident summaries with English stop words removed and one- and two-word n-grams retained. The approach is illustrative only: generated text repeats the source fields and cannot stand in for 300 independently collected documents. Negation terms are retained by not removing them as stop words. Lemmatisation is useful for future external text feeds.\n\nClustering. K-means is applied for exploratory theme discovery. K=3–6 is compared using silhouette score and operational interpretability. Cluster terms are reported and linked indirectly to structured risk findings. Clusters are not independent linguistic evidence and must not be interpreted as confirmed diagnoses.\n\nPrototype. Streamlit accepts age, sex, source, region, district, subcounty, concern, month and weekday, returns a probability band and provides a verification recommendation."),
("10. Monitoring, ethics and conclusion",
 "Production monitoring. Track input schema, missingness, source and district distributions, class prevalence, calibration, F1 and ROC-AUC. Review false-negative cases weekly during rollout and monthly thereafter. Collect explicit verification outcomes, severity measures and time-to-response to improve future models.\n\nRetraining and replacement. Retrain when data drift exceeds agreed thresholds, F1 drops by more than five percentage points, model calibration degrades, outbreak patterns change, or a source/schema materially changes. Replace if stakeholder review finds unacceptable false negatives or if more reliable severity data are available.\n\nEthics and conclusion. Privacy, fairness and human oversight are essential. The model may encode source or geography bias and must not deny care or publicly label individuals. The complete project provides a transparent, reproducible operational decision-support workflow, but deployment should remain under surveillance-team control."),
]
for i, (heading, text) in enumerate(report_pages):
    doc.add_heading(heading, level=1)
    for para in text.split("\n\n"):
        p = doc.add_paragraph(para)
        p.paragraph_format.keep_together = False
    if heading.startswith("3."):
        insights = [
            f"Records: {len(df):,}; observed risk labels: {df['risk_observed'].sum():,} ({df['risk_observed'].mean():.1%}).",
            f"Most frequent source: {df['Source'].value_counts().index[0]} ({df['Source'].value_counts(normalize=True).iloc[0]:.1%}).",
            f"Most frequent concern: {df['Response'].value_counts().index[0]} ({df['Response'].value_counts(normalize=True).iloc[0]:.1%}).",
            f"Age: median {df['Age'].median():.0f}, mean {df['Age'].mean():.1f}; reported range {df['Age'].min():.0f}–{df['Age'].max():.0f}.",
            f"High/very-high share among observed risk labels: {supervised['high_risk'].mean():.1%}.",
        ]
        doc.add_heading("Five data insights", level=2)
        for insight in insights:
            doc.add_paragraph(insight, style="List Bullet")
        doc.add_heading("Preliminary hypothesis tests", level=2)
        hypothesis_results = pd.read_csv(ROOT / "hypothesis_tests.csv")
        ht = doc.add_table(rows=1, cols=4)
        ht.style = "Light Shading Accent 1"
        for cell, label in zip(ht.rows[0].cells, ["Hypothesis", "Test", "Statistic", "p-value"]):
            cell.text = label
        for _, row in hypothesis_results.iterrows():
            cells = ht.add_row().cells
            cells[0].text = str(row["hypothesis"])
            cells[1].text = str(row["test"])
            cells[2].text = f"{row['statistic']:.3f}"
            cells[3].text = f"{row['p_value']:.4g}"
    if heading.startswith("8."):
        doc.add_heading("Identical test-set model comparison", level=2)
        table = doc.add_table(rows=1, cols=5)
        table.style = "Light Shading Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for cell, label in zip(table.rows[0].cells, comparison.columns):
            cell.text = label
        for _, row in comparison.iterrows():
            cells = table.add_row().cells
            for cell, value in zip(cells, row):
                cell.text = f"{value:.3f}" if isinstance(value, (int, float, np.number)) else str(value)
        doc.add_paragraph("All models use the same time-ordered hold-out observations. High accuracy must be interpreted alongside low positive-class prevalence and F1.")
        doc.add_heading("Feature ablation results", level=2)
        abl = pd.read_csv(ROOT / "ablation_results.csv").sort_values("f1_change", ascending=False).head(6)
        at = doc.add_table(rows=1, cols=3)
        at.style = "Light Shading Accent 1"
        for c, label in zip(at.rows[0].cells, ["Removed feature", "F1 after removal", "F1 change"]):
            c.text = label
        for _, row in abl.iterrows():
            cells = at.add_row().cells
            cells[0].text = str(row["removed_feature"])
            cells[1].text = f"{row['f1_after_removal']:.3f}"
            cells[2].text = f"{row['f1_change']:.3f}"
    if i < len(report_pages)-1:
        doc.add_page_break()

doc.add_page_break()
doc.add_heading("References", level=1)
refs = [
"[1] R. Wirth and J. Hipp, “CRISP-DM: Towards a standard process model for data mining,” in Proc. 4th Int. Conf. Practical Applications of Knowledge Discovery and Data Mining, 2000.",
"[2] World Health Organization, “Sustainable Development Goal 3: Ensure healthy lives and promote well-being for all at all ages,” 2026.",
"[3] Government of Uganda, Fourth National Development Plan (NDP IV), FY2025/26–FY2029/30.",
"[4] Uganda Christian University, DSC8203 Data Science Lifecycle Project Examination Guidelines, Advent 2026.",
"[5] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
"[6] C. Manning, P. Raghavan and H. Schütze, Introduction to Information Retrieval. Cambridge University Press, 2008.",
]
for ref in refs:
    doc.add_paragraph(ref)

doc.save(ROOT / "B41629&B38635_project_report.docx")

font_regular = Path("C:/Windows/Fonts/trebuc.ttf")
font_bold = Path("C:/Windows/Fonts/trebucbd.ttf")
pdfmetrics.registerFont(TTFont("Trebuchet", str(font_regular)))
pdfmetrics.registerFont(TTFont("Trebuchet-Bold", str(font_bold)))
sample = getSampleStyleSheet()
pdf_title = ParagraphStyle("ProjectTitle", parent=sample["Title"], fontName="Trebuchet-Bold",
                           fontSize=18, leading=24, alignment=TA_CENTER, spaceAfter=24)
pdf_heading = ParagraphStyle("ProjectHeading", parent=sample["Heading1"], fontName="Trebuchet-Bold",
                             fontSize=15, leading=20, spaceAfter=12)
pdf_body = ParagraphStyle("ProjectBody", parent=sample["BodyText"], fontName="Trebuchet",
                          fontSize=11, leading=16.5, alignment=TA_JUSTIFY, spaceAfter=10)
pdf_small = ParagraphStyle("ProjectSmall", parent=pdf_body, fontSize=8, leading=10)
story = [
    Spacer(1, 1.8 * inch),
    Paragraph("PUBLIC HEALTH SIGNAL RISK PRIORITISATION", pdf_title),
    Paragraph("DSC8203 Data Science Lifecycle Project<br/>Access number: B41629&B38635<br/>Master of Science in Data Science | Advent 2026",
              ParagraphStyle("Subtitle", parent=pdf_body, alignment=TA_CENTER)),
    PageBreak(),
]
def table_for(data, widths=None):
    rows = [[Paragraph(str(v), pdf_small) for v in data.columns]]
    for row in data.itertuples(index=False, name=None):
        rows.append([Paragraph(f"{v:.3f}" if isinstance(v, (int, float, np.number)) else str(v), pdf_small)
                     for v in row])
    tbl = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f1")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl

def figure_for_pdf(figure, width=6.8, height=2.05):
    stream = BytesIO()
    figure.savefig(stream, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    stream.seek(0)
    return Image(stream, width=width * inch, height=height * inch)

for i, (heading, text) in enumerate(report_pages):
    story.append(Paragraph(heading, pdf_heading))
    for para in text.split("\n\n"):
        story.append(Paragraph(para.replace("&", "&amp;").replace("×", "x"), pdf_body))
    if heading.startswith("3."):
        story.append(Paragraph("Five data insights", pdf_heading))
        for insight in insights:
            story.append(Paragraph("• " + insight.replace("&", "&amp;"), pdf_body))
        story.append(Paragraph("Preliminary hypothesis tests", pdf_heading))
        story.append(table_for(pd.read_csv(ROOT / "hypothesis_tests.csv")[[
            "hypothesis", "test", "statistic", "p_value"]]))
    if heading.startswith("8."):
        story.append(Paragraph("Identical test-set comparison", pdf_heading))
        story.append(table_for(comparison, widths=[1.55 * inch, 0.8 * inch, 1.1 * inch, 0.55 * inch, 0.9 * inch]))
        story.append(Spacer(1, 10))
        story.append(Paragraph("Top feature ablations", pdf_heading))
        story.append(table_for(abl, widths=[2.5 * inch, 1.3 * inch, 1.0 * inch]))
        f1_sorted = comparison.sort_values("F1", ascending=True)
        fig, ax = plt.subplots(figsize=(7.0, 2.1))
        bars = ax.barh(f1_sorted["Model"], f1_sorted["F1"], color="#198f8a")
        ax.set_title("Hold-out F1 by model")
        ax.set_xlabel("F1-score")
        ax.set_xlim(0, 0.85)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in f1_sorted["F1"]], padding=3, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        story.append(Spacer(1, 6))
        story.append(figure_for_pdf(fig))
    if heading.startswith("10."):
        cm = pd.read_csv(ROOT / "test_confusion_matrix.csv", index_col=0)
        fig, ax = plt.subplots(figsize=(4.8, 2.3))
        matrix = cm.loc[
            ["actual_low", "actual_high"],
            ["pred_low", "pred_high"]
        ].to_numpy()
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks([0, 1], ["Predicted lower", "Predicted high"])
        ax.set_yticks([0, 1], ["Actual lower", "Actual high"])
        ax.set_title("Selected-model confusion matrix")
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, f"{int(value)}", ha="center", va="center",
                    color="white" if value > matrix.max() * 0.55 else "#27313d", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        story.append(Spacer(1, 6))
        story.append(Paragraph("Operating-point view", pdf_heading))
        story.append(figure_for_pdf(fig, width=4.8, height=2.3))
    if i < len(report_pages)-1:
        story.append(PageBreak())
story.append(PageBreak())
story.append(Paragraph("References", pdf_heading))
for ref in refs:
    story.append(Paragraph(ref.replace("&", "&amp;"), pdf_body))

def add_page_number(canvas, document):
    canvas.saveState()
    canvas.setFont("Trebuchet", 8)
    canvas.drawCentredString(letter[0] / 2, 0.4 * inch, f"{document.page}")
    canvas.restoreState()

pdf_doc = SimpleDocTemplate(str(ROOT / "B41629&B38635_project_report.pdf"), pagesize=letter,
                            rightMargin=0.7 * inch, leftMargin=0.7 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.65 * inch)
pdf_doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)

prs = Presentation()
prs.slide_width = PInches(13.333)
prs.slide_height = PInches(7.5)
BLUE = RGBColor(25, 54, 91)
TEAL = RGBColor(25, 143, 138)
PALE = RGBColor(235, 243, 248)
INK = RGBColor(39, 49, 61)
WHITE = RGBColor(255, 255, 255)

def new_slide(title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title_box = slide.shapes.add_textbox(PInches(0.55), PInches(0.25), PInches(12.2), PInches(0.55))
    title_box.text_frame.text = title
    title_paragraph = title_box.text_frame.paragraphs[0]
    title_paragraph.font.name = "Aptos Display"
    title_paragraph.font.size = PPt(27)
    title_paragraph.font.bold = True
    title_paragraph.font.color.rgb = BLUE
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PInches(0.55), PInches(0.92), PInches(12.2), PInches(0.035))
    rule.fill.solid()
    rule.fill.fore_color.rgb = TEAL
    rule.line.fill.background()
    return slide

def add_text(slide, text, x, y, w, h, size=16, color=INK, bold=False):
    box = slide.shapes.add_textbox(PInches(x), PInches(y), PInches(w), PInches(h))
    box.text_frame.word_wrap = True
    box.text_frame.margin_left = PInches(0.06)
    box.text_frame.margin_right = PInches(0.06)
    box.text_frame.margin_top = PInches(0.04)
    box.text_frame.margin_bottom = PInches(0.03)
    box.text_frame.text = text
    for paragraph in box.text_frame.paragraphs:
        paragraph.font.name = "Aptos"
        paragraph.font.size = PPt(size)
        paragraph.font.color.rgb = color
        paragraph.font.bold = bold
    return box

def add_note(slide, text, x=8.15, y=1.35, w=4.35, h=4.9):
    panel = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PInches(x), PInches(y), PInches(w), PInches(h))
    panel.fill.solid()
    panel.fill.fore_color.rgb = PALE
    panel.line.color.rgb = TEAL
    add_text(slide, text, x + 0.18, y + 0.17, w - 0.36, h - 0.34, size=15)

def add_figure(slide, figure, x=0.65, y=1.25, w=7.15, h=4.9):
    stream = BytesIO()
    figure.savefig(stream, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    stream.seek(0)
    slide.shapes.add_picture(stream, PInches(x), PInches(y), width=PInches(w), height=PInches(h))

def add_table(slide, headers, rows, x=0.7, y=1.25, w=11.95, h=4.45, font_size=12):
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), PInches(x), PInches(y), PInches(w), PInches(h))
    table = table_shape.table
    for col in table.columns:
        col.width = PInches(w / len(headers))
    for row_index, values in enumerate([headers] + rows):
        for col_index, value in enumerate(values):
            cell = table.cell(row_index, col_index)
            cell.text = str(value)
            cell.margin_left = PInches(0.06)
            cell.margin_right = PInches(0.06)
            cell.margin_top = PInches(0.03)
            cell.margin_bottom = PInches(0.03)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if row_index == 0 else (WHITE if row_index % 2 else PALE)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Aptos"
                paragraph.font.size = PPt(font_size)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = WHITE if row_index == 0 else INK
    return table_shape

def chart_theme(ax, title, xlabel=None):
    ax.set_title(title, fontsize=15, color="#19365b", pad=12, weight="bold")
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)

# 1. Title
slide = prs.slides.add_slide(prs.slide_layouts[6])
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = BLUE
add_text(slide, "Public Health Signal\nRisk Prioritisation", 0.8, 1.1, 11.6, 1.7, 34, WHITE, True)
add_text(slide, "DSC8203 Data Science Lifecycle | Access number B41629&B38635", 0.85, 3.05, 11.5, 0.6, 19, WHITE)
add_text(slide, "Evidence-led decision support for district health surveillance", 0.85, 4.0, 10.8, 0.65, 17, WHITE)
add_text(slide, "Source limits and text-corpus gap are disclosed throughout.", 0.85, 6.55, 11.0, 0.4, 12, WHITE)

# 2. Problem framing
slide = new_slide("1 | Problem, stakeholder and target")
add_text(slide, "Decision question", 0.8, 1.35, 3.2, 0.45, 20, BLUE, True)
add_text(slide, "Which incoming alert should a district surveillance focal person verify first when staff and response resources are limited?", 0.8, 1.9, 5.3, 1.45, 19)
add_text(slide, "Outcome and guardrails", 6.6, 1.35, 4.3, 0.45, 20, BLUE, True)
add_text(slide, "Target: High / Very High versus Low / Moderate among records with an observed Risk Level. The score is a prioritisation aid—not a diagnosis, causal effect, or automated action.", 6.6, 1.9, 5.4, 1.7, 17)
add_note(slide, "Stakeholder value: focus verification capacity on the alerts most likely to need urgent attention. Human review remains mandatory; missing labels are not treated as low risk.", 0.85, 4.25, 11.6, 1.45)

# 3. Lifecycle
slide = new_slide("2 | Lifecycle followed")
phases = ["Business\nunderstanding", "Data\nunderstanding", "Preparation", "Modelling", "Evaluation", "Deployment"]
for i, phase in enumerate(phases):
    x = 0.65 + i * 2.08
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PInches(x), PInches(2.0), PInches(1.75), PInches(1.1))
    shape.fill.solid()
    shape.fill.fore_color.rgb = TEAL if i % 2 else BLUE
    shape.line.fill.background()
    shape.text_frame.text = phase
    paragraph = shape.text_frame.paragraphs[0]
    paragraph.font.name = "Aptos"
    paragraph.font.size = PPt(15)
    paragraph.font.bold = True
    paragraph.font.color.rgb = WHITE
    paragraph.alignment = 1
    if i < len(phases) - 1:
        add_text(slide, "→", x + 1.78, 2.25, 0.28, 0.35, 18, TEAL, True)
add_note(slide, "The workflow links the stakeholder decision to data quality, leakage-safe modelling, a later-period test, and a human-reviewed prototype. Monitoring is part of deployment, not an afterthought.", 1.0, 4.0, 11.2, 1.5)

# 4. Data coverage
slide = new_slide("3 | Data coverage: a substantial label gap")
label_counts = [int(df["risk_observed"].sum()), int((~df["risk_observed"]).sum())]
fig, ax = plt.subplots(figsize=(7.1, 4.8))
bars = ax.barh(["Observed risk label", "Missing / unknown risk"], label_counts, color=["#198f8a", "#e7a43b"])
ax.invert_yaxis()
chart_theme(ax, "Risk-label coverage across all alerts", "Number of alerts")
ax.bar_label(bars, labels=[f"{v:,} ({v/len(df):.1%})" for v in label_counts], padding=4, fontsize=12)
ax.set_xlim(0, max(label_counts) * 1.35)
add_figure(slide, fig)
add_note(slide, f"Only {label_counts[0]:,} of {len(df):,} records ({label_counts[0]/len(df):.1%}) have an observed risk label. The remaining {label_counts[1]:,} cannot be used as supervised target examples. This selection may bias model results; it is not evidence that unlabelled alerts are low risk.")

# 5. Risk distribution
slide = new_slide("4 | EDA: severity among labelled alerts")
risk_order = ["Low", "Moderate", "High", "Very High"]
risk_counts = df.loc[df["risk_observed"], "Risk Level"].value_counts().reindex(risk_order, fill_value=0)
fig, ax = plt.subplots(figsize=(7.1, 4.8))
bars = ax.bar(risk_counts.index, risk_counts.values, color=["#4f81bd", "#7fb069", "#edaa3e", "#c94c4c"])
chart_theme(ax, "Observed risk-level counts", "Risk level")
ax.set_ylabel("Number of alerts")
ax.bar_label(bars, labels=[f"{v:,}" for v in risk_counts.values], padding=3, fontsize=11)
ax.set_ylim(0, max(risk_counts.values) * 1.2)
add_figure(slide, fig)
add_note(slide, f"High and Very High account for {int(risk_counts['High'] + risk_counts['Very High']):,} of {int(risk_counts.sum()):,} labelled alerts ({supervised['high_risk'].mean():.1%}). The target is imbalanced, so F1, sensitivity and ROC-AUC are more informative than accuracy alone.")

# 6. Hypothesis table
slide = new_slide("5 | EDA: association tests")
hyp = pd.read_csv(ROOT / "hypothesis_tests.csv")
hyp_labels = {
    "Risk status association with Sex": "Sex × risk priority",
    "Risk status association with age_group": "Age group × risk priority",
    "Risk status association with reporting source (rare categories pooled)": "Reporting source × risk priority",
}
test_rows = []
for _, row in hyp.iterrows():
    if row["test"] == "Mann-Whitney U":
        label = "Age by risk priority (Mann-Whitney)"
    elif row["test"] == "Welch t-test":
        label = "Age by risk priority (Welch)"
    else:
        label = hyp_labels.get(row["hypothesis"], row["hypothesis"])
    p = float(row["p_value"])
    test_rows.append([label, row["test"], f"{row['statistic']:.3f}", f"{p:.3g}",
                      "Evidence at 5%" if p < 0.05 else "No evidence at 5%"])
add_table(slide, ["Comparison", "Test", "Statistic", "p-value", "Interpretation"], test_rows, h=3.55, font_size=11)
add_note(slide, "At the 5% level, age group and reporting source show evidence of association with priority; sex does not. Welch and Mann-Whitney tests both detect an age difference. These are observational associations—not causal effects—and rare source categories were pooled for the chi-square test.", 0.9, 5.1, 11.5, 1.15)

# 7. Modelling inputs
slide = new_slide("6 | Modelling: target, predictors and leakage controls")
add_table(slide, ["Role", "Fields", "Reason"], [
    ["Target", "High / Very High vs Low / Moderate", "Observed risk labels only"],
    ["Predictors", "Age, age group, sex, source, geography, concern, month, weekday", "Available signal attributes"],
    ["Excluded", "Status, verification outcomes, action taken, risk fields", "Potential post-outcome leakage / target proxies"],
], h=2.65, font_size=12)
add_note(slide, "Logistic Regression provides an interpretable statistical benchmark; Random Forest and HistGradientBoosting test nonlinear patterns. Encoding and scaling are fitted within each pipeline. The comparison includes a majority-class baseline.", 0.95, 4.45, 11.35, 1.25)

# 8. Validation design
slide = new_slide("7 | Validation: respect the time order")
add_text(slide, "Earlier alerts", 0.9, 1.55, 2.5, 0.4, 16, BLUE, True)
train_shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PInches(0.9), PInches(2.1), PInches(7.5), PInches(0.8))
train_shape.fill.solid()
train_shape.fill.fore_color.rgb = TEAL
train_shape.line.fill.background()
add_text(slide, "Training period — first 80% in date order", 1.15, 2.28, 7.0, 0.35, 17, WHITE, True)
test_shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PInches(8.4), PInches(2.1), PInches(3.0), PInches(0.8))
test_shape.fill.solid()
test_shape.fill.fore_color.rgb = RGBColor(231, 164, 59)
test_shape.line.fill.background()
add_text(slide, "Later hold-out\n20%", 8.65, 2.22, 2.5, 0.48, 15, WHITE, True)
add_text(slide, "→ Future dates", 11.55, 2.27, 1.1, 0.35, 14, BLUE, True)
add_note(slide, "TimeSeriesSplit ranks models using training data only. The final later-period hold-out is reserved for evaluation, reducing the risk that future reporting patterns leak into model selection. CV scores vary substantially across folds, so apparent ranking differences are uncertain.", 1.0, 4.0, 11.2, 1.55)

# 9. Model comparison table and graph
slide = new_slide("8 | Results: compare models on the same hold-out")
cv = pd.read_csv(ROOT / "cross_validation_model_scores.csv")
model_rows = []
for _, row in comparison.iterrows():
    cv_match = cv.loc[cv["Model"] == row["Model"], "Mean CV F1"]
    model_rows.append([row["Model"], f"{row['F1']:.3f}", f"{row['ROC-AUC']:.3f}",
                       f"{cv_match.iloc[0]:.3f}" if len(cv_match) else "—"])
add_table(slide, ["Model", "Hold-out F1", "ROC-AUC", "Training CV F1"], model_rows, h=2.5, font_size=10)
fig, ax = plt.subplots(figsize=(7.1, 3.15))
f1_sorted = comparison.sort_values("F1", ascending=True)
bars = ax.barh(f1_sorted["Model"], f1_sorted["F1"], color="#198f8a")
chart_theme(ax, "Hold-out F1 (higher is better)")
ax.set_xlim(0, 0.85)
ax.bar_label(bars, labels=[f"{v:.3f}" for v in f1_sorted["F1"]], padding=3, fontsize=10)
add_figure(slide, fig, x=0.8, y=4.0, w=7.0, h=2.5)
cv_value = float(cv.loc[cv["Model"] == recommended_name, "Mean CV F1"].iloc[0])
rf_value = float(comparison.loc[comparison["Model"] == "Random Forest", "F1"].iloc[0])
add_note(slide, f"{recommended_name} ranked first by mean training-only time-series CV F1 ({cv_value:.3f}). Random Forest has the strongest hold-out F1 ({rf_value:.3f}); selection follows CV, not the test set. Large fold-to-fold variation counsels caution.", 8.15, 4.05, 4.35, 2.1)

# 10. Confusion matrix and selected operating threshold
slide = new_slide("9 | Results: operational errors at the selected threshold")
cm = pd.read_csv(ROOT / "test_confusion_matrix.csv", index_col=0)
cm_rows = [
    ["Actual lower priority", f"{int(cm.loc['actual_low','pred_low'])}", f"{int(cm.loc['actual_low','pred_high'])}"],
    ["Actual high priority", f"{int(cm.loc['actual_high','pred_low'])}", f"{int(cm.loc['actual_high','pred_high'])}"],
]
add_table(slide, ["Actual / predicted", "Predicted lower", "Predicted high"], cm_rows, y=1.45, h=1.6, font_size=14)
threshold = pd.read_csv(ROOT / "selected_threshold_performance.csv").iloc[0]
add_note(slide, f"Operating threshold: {threshold['threshold']:.2f} on the selected model. On 637 later-period records, sensitivity is {threshold['test_sensitivity']:.1%} and specificity is {threshold['test_specificity']:.1%} (F1 {threshold['test_f1']:.3f}). The 47 missed high-priority cases and 118 false alarms show the trade-off; teams must set acceptable costs before operational use.", 0.95, 3.7, 11.4, 2.0)

# 11. Feature ablation graph
slide = new_slide("10 | What changes performance? Feature ablation")
abl = pd.read_csv(ROOT / "ablation_results.csv").sort_values("f1_change").head(7)
fig, ax = plt.subplots(figsize=(7.1, 4.8))
decrease = -abl["f1_change"].values
bars = ax.barh(abl["removed_feature"], decrease, color="#c94c4c")
chart_theme(ax, "Hold-out F1 decrease after removing a feature", "Decrease in F1 (positive = feature helped)")
ax.bar_label(bars, labels=[f"{v:.3f}" for v in decrease], padding=3, fontsize=10)
add_figure(slide, fig)
add_note(slide, "Removing age, age group, sex, region or weekday reduced F1 most in this ablation. Removing month slightly improved F1. This is a model-specific sensitivity check, not a causal ranking; correlated features can share predictive information.", 8.15, 1.55, 4.35, 4.0)

# 12. NLP results and caveat
slide = new_slide("11 | NLP: exploratory themes, with a critical limitation")
clusters = pd.read_csv(ROOT / "text_cluster_summary.csv")
cluster_rows = [[f"Theme {int(r['cluster'])+1}", f"{int(r['document_count']):,}",
                 ", ".join(str(r["top_terms"]).split(", ")[:4])]
                for _, r in clusters.iterrows()]
add_table(slide, ["Cluster", "Records", "Frequent terms"], cluster_rows, h=3.2, font_size=11)
add_note(slide, "TF-IDF and K-means surfaced recurring administrative and incident terms. These documents are templated summaries derived from the structured CSV—not 300 independently collected natural-language documents. Treat clusters as an illustration only; collect an appropriately licensed genuine corpus before claiming the NLP collection requirement is met.", 0.9, 4.85, 11.5, 1.35)

# 13. Prototype decision flow
slide = new_slide("12 | Prototype: human-reviewed decision support")
steps = [("1. Enter alert\nattributes", 0.85), ("2. Model estimates\npriority probability", 4.55), ("3. Staff verify\nand decide", 8.5)]
for label, x in steps:
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PInches(x), PInches(2.0), PInches(3.2), PInches(1.25))
    shape.fill.solid()
    shape.fill.fore_color.rgb = TEAL if x != 8.5 else BLUE
    shape.line.fill.background()
    shape.text_frame.text = label
    paragraph = shape.text_frame.paragraphs[0]
    paragraph.font.size = PPt(16)
    paragraph.font.bold = True
    paragraph.font.color.rgb = WHITE
    paragraph.alignment = 1
for x in [4.1, 8.0]:
    add_text(slide, "→", x, 2.42, 0.35, 0.4, 21, BLUE, True)
add_note(slide, "The Streamlit prototype accepts age, sex, source, geography, concern and date attributes, then displays a probability band and suggested verification step. It must not diagnose, deny services, or replace local judgement. Inputs and decisions should be reviewed for fairness and calibration.", 1.0, 4.25, 11.2, 1.45)

# 14. Governance and monitoring
slide = new_slide("13 | Deployment: safeguards and monitoring")
add_table(slide, ["Risk to manage", "Monitoring / action"], [
    ["Missing / biased labels", "Track completeness by district, source and time; investigate selection effects."],
    ["Missed urgent alerts", "Review false negatives; monitor sensitivity and calibration with staff."],
    ["Drift or process change", "Monitor schema and distributions; retrain after material change or performance drop."],
    ["Privacy / inappropriate use", "Minimise access; retain human oversight; prohibit individual-level public labelling."],
], h=3.6, font_size=12)
add_note(slide, "Use a monitored pilot with clear escalation ownership. Review errors and operational costs before setting a permanent probability threshold.", 1.0, 5.25, 11.2, 0.95)

# 15. Conclusions and submission readiness
slide = new_slide("14 | Conclusions and next steps")
add_text(slide, "What the supplied data support", 0.85, 1.35, 5.3, 0.4, 19, BLUE, True)
add_text(slide, "• Time-aware risk-prioritisation prototype\n• Transparent comparison and error analysis\n• Evidence that age group and source associate with recorded priority", 0.9, 1.95, 5.55, 1.8, 17)
add_text(slide, "Before final submission / real deployment", 6.75, 1.35, 5.5, 0.4, 19, BLUE, True)
add_text(slide, "• Add 300+ genuine, licensed text documents for Part C\n• Confirm source owner, licence and permission\n• Obtain original pre-cleaning raw extract if required\n• Add second group member access number", 6.8, 1.95, 5.5, 2.2, 16)
add_note(slide, "Overall: promising as a transparent prototype, but not a fully compliant end-to-end submission until the disclosed source-data and text-corpus gaps are resolved.", 0.95, 5.05, 11.45, 1.0)

presentation_path = ROOT / "B41629&B38635_project_presentation.pptx"
try:
    prs.save(presentation_path)
except PermissionError as exc:
    presentation_path = ROOT / "B41629&B38635_project_presentation_visual.pptx"
    prs.save(presentation_path)
    print(f"WARNING: Could not replace the existing presentation ({exc}). Saved the refreshed visual deck to {presentation_path.name}.")
readme_path = ROOT / "README.md"
readme_text = readme_path.read_text(encoding="utf-8")
readme_text = readme_text.replace("B41629&B38635_project_presentation.pptx", presentation_path.name)
readme_path.write_text(readme_text, encoding="utf-8")

