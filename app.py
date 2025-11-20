import streamlit as st
import numpy as np
import pandas as pd
import joblib

model = joblib.load('model.pkl')
model_features = joblib.load('model_features.pkl')

st.set_page_config(page_title='Titanic Survival Predictor', page_icon='🚢', layout='centered')

with open('style.css') as file:
   st.markdown(f"<style>{file.read()}</style>", unsafe_allow_html=True)

st.title("🚢 Titanic Survival Predictor App")
st.write("Enter the details below to predict survival.")

age = st.slider("Age of passenger", min_value=0, max_value=80, value=30)

pclass = st.selectbox("Passenger class (1 = 1st, 2 = 2nd, 3 = 3rd)", options=[1, 2, 3], index=2)

sex = st.selectbox("Sex", options=["male", "female"])

sibsp = st.number_input("Number of siblings/spouses aboard (SibSp)", min_value=0, max_value=10, value=0)

parch = st.number_input("Number of parents/children aboard (Parch)", min_value=0, max_value=10, value=0)

fare = st.number_input("Fare (as paid on Titanic)", min_value=0.0, value=32.0, step=0.1)

embarked = st.selectbox("Port of Embarkation", options=["S", "C", "Q"])

input_data = pd.DataFrame(columns=model_features)
input_data.loc[0,['Age']] = [age]

input_data = input_data.fillna(0)

if st.button("Survival Value"):
    prediction = model.predict(input_data)
    st.success(f"Survival Value: {prediction}")
