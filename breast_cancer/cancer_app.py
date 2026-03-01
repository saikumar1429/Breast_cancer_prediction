
import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer

model = joblib.load("cancer_model.pkl")

data = load_breast_cancer()
feature_names = data.feature_names

st.title("🩺 Breast Cancer Diagnosis Predictor")
st.write("Enter the tumor's measurements to predict whether it's benign or malignant.")

input_data = []

for feature in feature_names:
    value = st.number_input(f"{feature}", min_value=0.0, step=0.1)
    input_data.append(value)

if st.button("Predict"):
    prediction = model.predict([input_data])
    prediction_proba = model.predict_proba([input_data])

    result = "Benign" if prediction[0] == 1 else "Malignant"
    confidence = prediction_proba[0][prediction[0]] * 100

    st.success(f"🧬 Prediction: **{result}**")
    st.info(f"Confidence: {confidence:.2f}%")

