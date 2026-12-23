"""
Lab 12 OEL - Bike Rental Demand & Capacity Alert website
Name: Ali Mustafa | Reg No: 235141
"""

import os

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join("model", "models.joblib")

st.set_page_config(page_title="Bike Rental Demand Predictor", page_icon="🚲")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


bundle = load_bundle()
FEATURE_ORDER = bundle["feature_order"]
CUTOFF = bundle["cutoff"]
CLASS_LABELS = bundle["class_labels"]
NORM_MAX = bundle["norm_max"]
SCORES = bundle["scores"]

SEASON_OPTS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEEKDAY_OPTS = {0: "Sunday", 1: "Monday", 2: "Tuesday", 3: "Wednesday",
                4: "Thursday", 5: "Friday", 6: "Saturday"}
WEATHER_OPTS = {
    1: "Clear / few clouds",
    2: "Mist / cloudy",
    3: "Light rain or snow",
    4: "Heavy rain / snow / fog",
}

st.title("🚲 Bike Rental Demand & Capacity Alert")
st.markdown(
    f"""
For a **bike-share station operator** who needs to decide when to send extra bicycles.
Enter the expected conditions for an upcoming hour and click **Predict** to see:

1. The estimated number of hourly rentals (Linear Regression).
2. A capacity alert from a **{bundle['classifier_name']}** classifier, which flags
   hours where demand is likely to reach or exceed **{CUTOFF} rentals** — the
   station's available-bicycle capacity in this scenario.
"""
)

with st.form("prediction_form"):
    st.subheader("Expected conditions for the hour")

    c1, c2 = st.columns(2)
    with c1:
        hr = st.number_input("Hour of day (0-23)", min_value=0, max_value=23, value=8, step=1)
        weekday_label = st.selectbox("Day of week", list(WEEKDAY_OPTS.values()), index=1)
        season_label = st.selectbox("Season", list(SEASON_OPTS.values()), index=3)
        holiday = st.selectbox("Is it a public holiday?", ["No", "Yes"], index=0)
        workingday = st.selectbox("Is it a working day?", ["Yes", "No"], index=0)

    with c2:
        weather_label = st.selectbox("Weather situation", list(WEATHER_OPTS.values()), index=0)
        temp_c = st.number_input("Temperature (°C, 0-41)", min_value=0.0, max_value=41.0, value=20.0, step=0.5)
        hum_pct = st.number_input("Relative humidity (%, 0-100)", min_value=0.0, max_value=100.0, value=50.0, step=1.0)
        wind = st.number_input("Wind speed (normalised scale, 0-67)", min_value=0.0, max_value=67.0, value=10.0, step=0.5)

    submitted = st.form_submit_button("Predict")

if submitted:
    errors = []
    if not (0 <= hr <= 23):
        errors.append("Hour of day must be between 0 and 23.")
    if not (0 <= temp_c <= 41):
        errors.append("Temperature must be between 0 and 41 °C.")
    if not (0 <= hum_pct <= 100):
        errors.append("Humidity must be between 0 and 100%.")
    if not (0 <= wind <= 67):
        errors.append("Wind speed must be between 0 and 67.")

    if errors:
        st.error("Please correct the following before predicting:\n\n- " + "\n- ".join(errors))
    else:
        season_val = [k for k, v in SEASON_OPTS.items() if v == season_label][0]
        weekday_val = [k for k, v in WEEKDAY_OPTS.items() if v == weekday_label][0]
        weather_val = [k for k, v in WEATHER_OPTS.items() if v == weather_label][0]
        holiday_val = 1 if holiday == "Yes" else 0
        workingday_val = 1 if workingday == "Yes" else 0

        row = {
            "season": season_val,
            "hr": int(hr),
            "holiday": holiday_val,
            "weekday": weekday_val,
            "workingday": workingday_val,
            "weathersit": weather_val,
            "temp": temp_c / NORM_MAX["temp"],
            "hum": hum_pct / NORM_MAX["hum"],
            "windspeed": wind / NORM_MAX["windspeed"],
        }
        X = pd.DataFrame([row])[FEATURE_ORDER]

        estimate = bundle["regressor"].predict(X)[0]
        estimate = max(0, round(estimate))
        alert_code = bundle["classifier"].predict(X)[0]
        alert_label = CLASS_LABELS[alert_code]

        st.success("Prediction complete")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Estimated hourly rentals (Linear Regression)", f"{estimate} bikes")
        with col2:
            if alert_code == 1:
                st.metric(f"Capacity alert ({bundle['classifier_name']})", "⚠️ " + alert_label)
            else:
                st.metric(f"Capacity alert ({bundle['classifier_name']})", "✅ " + alert_label)

        if (estimate >= CUTOFF) != bool(alert_code):
            st.warning(
                "The estimate and the alert disagree: the regression model minimises average "
                "error across all hours, while the classifier is optimised specifically to catch "
                f"hours at/above the {CUTOFF}-rental cutoff. Treat the alert as the primary signal "
                "for staffing decisions, and the estimate as a planning figure."
            )

        st.caption(
            f"Models used: Linear Regression (regression) and {bundle['classifier_name']} "
            f"(classification). Limitation: both were trained on 2011-2012 Washington D.C. "
            f"weather and ridership patterns, so predictions for very different cities or climates "
            f"should be checked against recent local data before acting."
        )

with st.expander("Model performance (validation & test)"):
    st.write(f"Regression validation MAE: **{SCORES['reg_val_mae']:.1f} rentals** "
             f"(median baseline: {SCORES['baseline_val_mae']:.1f})")
    st.write(f"Regression test MAE: **{SCORES['reg_test_mae']:.1f} rentals**")
    st.write("Classifier validation comparison (recall / precision):")
    st.dataframe(pd.DataFrame(SCORES["clf_val_table"]).T)
    st.write(f"Selected classifier test recall: **{SCORES['clf_test_recall']:.3f}**, "
             f"test precision: **{SCORES['clf_test_precision']:.3f}**")
    st.write("Test confusion matrix [[TN, FP], [FN, TP]]:")
    st.write(SCORES["confusion_matrix"])
