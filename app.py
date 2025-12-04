import streamlit as st
import pickle
import numpy as np

# ------------------------
# Load trained model
# ------------------------
with open("model2.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Ice-Cream Product Rating Prediction 🍦")
st.write("Enter the product details to predict its rating:")

# ------------------------
# User Input
# ------------------------
rating_count = st.number_input("Rating Count", min_value=0, value=100)
name_length = st.number_input("Name Length (number of characters)", min_value=0, value=10)
description_length = st.number_input("Description Length (number of characters)", min_value=0, value=50)
ingredients_count = st.number_input("Number of Ingredients", min_value=0, value=5)

# ------------------------
# Prediction
# ------------------------
if st.button("Predict Rating"):
    features = np.array([[rating_count, name_length, description_length, ingredients_count]])
    prediction = model.predict(features)
    st.success(f"The predicted rating is: **{prediction[0]:.2f}**")
