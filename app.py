import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("Titanic Survival Prediction")

st.write(
    "Enter passenger details to estimate the chance "
    "of survival using our Machine Learning model."
)

pclass = st.selectbox("Ticket Class", [1, 2, 3])

sex = st.radio("Sex", ["Female", "Male"])

age = st.slider("Age", 1, 80, 30)

fare = st.slider("Ticket Fare", 0, 500, 30)

if st.button("Predict Survival"):
    try:
        model = load_model()

        passenger = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=FEATURES
        )

        probability = model.predict_proba(passenger)[0][1]

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

        prediction = model.predict(passenger)[0]

        if prediction == 1:
            st.success("The model predicts: Likely to Survive!")
        else:
            st.warning("The model predicts: Unlikely to Survive.")

        st.caption(
            "This is an educational prediction based on historical "
            "Titanic data, not a guarantee."
        )

    except FileNotFoundError:
        st.error("Model file not found. Please train and save the model first.")