import streamlit as st
import pandas as pd
import tensorflow as tf
import pickle
from sklearn.preprocessing import StandardScaler

# Load model
model = tf.keras.models.load_model("regression_model.h5")

# Load preprocessors
with open("labelencoder.pkl", "rb") as file:
    label_encoder = pickle.load(file)

with open("onehotencoder.pkl", "rb") as file:
    onehot_encoder = pickle.load(file)

# Load the original dataset and rebuild the scaler using the same preprocessing pipeline
raw_df = pd.read_csv("Churn_Modelling.csv")
raw_df = raw_df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)
raw_df["Gender"] = label_encoder.transform(raw_df["Gender"])
geo_encoded = onehot_encoder.transform(raw_df[["Geography"]]).toarray()
geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder.get_feature_names_out(["Geography"])
)
raw_df = pd.concat([raw_df.drop("Geography", axis=1), geo_encoded_df], axis=1)

scaler = StandardScaler()
scaler.fit(raw_df.drop("EstimatedSalary", axis=1))

st.title("💰 Estimated Salary Prediction")

# Inputs
geography = st.selectbox("Geography", onehot_encoder.categories_[0])
gender = st.selectbox("Gender", label_encoder.classes_)
age = st.slider("Age", int(raw_df["Age"].min()), int(raw_df["Age"].max()), int(raw_df["Age"].median()))
tenure = st.slider("Tenure", int(raw_df["Tenure"].min()), int(raw_df["Tenure"].max()), int(raw_df["Tenure"].median()))
credit_score = st.number_input("Credit Score", int(raw_df["CreditScore"].min()), int(raw_df["CreditScore"].max()), int(raw_df["CreditScore"].median()))
balance = st.number_input("Balance", float(raw_df["Balance"].min()), float(raw_df["Balance"].max()), float(raw_df["Balance"].median()))
num_of_products = st.slider("Number of Products", int(raw_df["NumOfProducts"].min()), int(raw_df["NumOfProducts"].max()), int(raw_df["NumOfProducts"].median()))
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])
exited = st.selectbox("Exited", [0, 1])

input_data = pd.DataFrame({
    "CreditScore": [credit_score],
    "Gender": [label_encoder.transform([gender])[0]],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts": [num_of_products],
    "HasCrCard": [has_cr_card],
    "IsActiveMember": [is_active_member],
    "Exited": [exited]
})

geo_df = pd.DataFrame({"Geography": [geography]})
geo_encoded = onehot_encoder.transform(geo_df)

geo_encoded_df = pd.DataFrame(
    geo_encoded.toarray(),
    columns=onehot_encoder.get_feature_names_out(["Geography"])
)

input_data = pd.concat([input_data, geo_encoded_df], axis=1)

scaled_input = scaler.transform(input_data)

if st.button("Predict Salary"):
    salary = model.predict(scaled_input)
    st.success(f"Predicted Estimated Salary: ${salary[0][0]:,.2f}")