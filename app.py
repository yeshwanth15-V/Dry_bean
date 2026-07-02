import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# Load Saved Files
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Dry Bean Classification",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Dry Bean Classification")
st.write("Enter the bean measurements below and click **Predict Bean Type**.")

# -----------------------------
# User Inputs
# -----------------------------
Area = st.number_input("Area", value=28395.0)
Perimeter = st.number_input("Perimeter", value=610.291)
MajorAxisLength = st.number_input("Major Axis Length", value=208.178117)
MinorAxisLength = st.number_input("Minor Axis Length", value=173.888747)
AspectRatio = st.number_input("Aspect Ratio", value=1.197191)
Eccentricity = st.number_input("Eccentricity", value=0.549812)
ConvexArea = st.number_input("Convex Area", value=28715.0)
EquivDiameter = st.number_input("Equivalent Diameter", value=190.141097)
Extent = st.number_input("Extent", value=0.763923)
Solidity = st.number_input("Solidity", value=0.988856)
Roundness = st.number_input("Roundness", value=0.958027)
Compactness = st.number_input("Compactness", value=0.913358)
ShapeFactor1 = st.number_input("Shape Factor 1", value=0.007332)
ShapeFactor2 = st.number_input("Shape Factor 2", value=0.003147)
ShapeFactor3 = st.number_input("Shape Factor 3", value=0.834222)
ShapeFactor4 = st.number_input("Shape Factor 4", value=0.998724)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Bean Type"):

    input_data = pd.DataFrame([[
        Area,
        Perimeter,
        MajorAxisLength,
        MinorAxisLength,
        AspectRatio,
        Eccentricity,
        ConvexArea,
        EquivDiameter,
        Extent,
        Solidity,
        Roundness,
        Compactness,
        ShapeFactor1,
        ShapeFactor2,
        ShapeFactor3,
        ShapeFactor4
    ]], columns=[
        "Area",
        "Perimeter",
        "MajorAxisLength",
        "MinorAxisLength",
        "AspectRation",     # <-- IMPORTANT: Must match the training dataset
        "Eccentricity",
        "ConvexArea",
        "EquivDiameter",
        "Extent",
        "Solidity",
        "roundness",        # <-- lowercase because your dataset uses 'roundness'
        "Compactness",
        "ShapeFactor1",
        "ShapeFactor2",
        "ShapeFactor3",
        "ShapeFactor4"
    ])

    # Scale Input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    # Convert Label Back
    bean_name = le.inverse_transform(prediction)

    # Probability
    probability = model.predict_proba(input_scaled)
    confidence = probability.max() * 100

    st.success(f"🌱 Predicted Dry Bean: **{bean_name[0]}**")
    st.info(f"🎯 Confidence: **{confidence:.2f}%**")
