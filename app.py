import streamlit as st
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
