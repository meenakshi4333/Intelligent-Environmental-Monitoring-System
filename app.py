
import streamlit as st
import joblib
import ollama
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Disaster Prediction System",
    page_icon="🌍",
    layout="wide"
)

# Load trained models
@st.cache_resource
def load_models():
    model = joblib.load("xgboost_co_model.pkl")
    imputer = joblib.load("co_imputer.pkl")
    return model, imputer

xgb_model, imputer = load_models()

# Dashboard heading
st.title("🌍 Intelligent Environmental Monitoring System")
st.write(
    "An integrated XGBoost and Large Language Model "
    "framework for environmental prediction and alert generation."
)

st.info("Demo mode: Enter sample environmental sensor readings. These are not live sensor measurements.")

st.subheader("Environmental Sensor Inputs")

# Sensor input fields
col1, col2, col3 = st.columns(3)

with col1:
    pt08_s1 = st.number_input("PT08.S1(CO)", value=1000.0)
    c6h6 = st.number_input("C6H6(GT)", value=5.0)
    pt08_s2 = st.number_input("PT08.S2(NMHC)", value=900.0)
    nox = st.number_input("NOx(GT)", value=150.0)

with col2:
    pt08_s3 = st.number_input("PT08.S3(NOx)", value=1000.0)
    no2 = st.number_input("NO2(GT)", value=80.0)
    pt08_s4 = st.number_input("PT08.S4(NO2)", value=1000.0)
    pt08_s5 = st.number_input("PT08.S5(O3)", value=900.0)

with col3:
    temperature = st.number_input("Temperature (T)", value=25.0)
    humidity = st.number_input("Relative Humidity (RH)", value=50.0)
    absolute_humidity = st.number_input("Absolute Humidity (AH)", value=1.0)

if st.button("Predict CO Level", type="primary"):

    sensor_data = pd.DataFrame([{
        "PT08.S1(CO)": pt08_s1,
        "C6H6(GT)": c6h6,
        "PT08.S2(NMHC)": pt08_s2,
        "NOx(GT)": nox,
        "PT08.S3(NOx)": pt08_s3,
        "NO2(GT)": no2,
        "PT08.S4(NO2)": pt08_s4,
        "PT08.S5(O3)": pt08_s5,
        "T": temperature,
        "RH": humidity,
        "AH": absolute_humidity
    }])

    # Apply preprocessing and predict
    processed_data = imputer.transform(sensor_data)
    prediction = float(xgb_model.predict(processed_data)[0])

    st.subheader("XGBoost Prediction")
    st.metric("Predicted CO(GT)", f"{prediction:.3f}")

    st.caption(
        "This is a model estimate based on entered sample values, "
        "not a verified live air-quality measurement or safety assessment."
    )

    # Generate AI explanation
    st.subheader("AI-Generated Explanation")

    with st.spinner("Llama 3.2 is generating an explanation..."):

        prompt = f"""
        You are an environmental monitoring AI assistant.

        CO(GT) means Carbon Monoxide concentration measured
        by an air-quality monitoring sensor.

        The XGBoost model predicted a CO measurement of
        {prediction:.3f}.

        Explain this prediction in simple English.
        Explain why carbon monoxide monitoring matters.

        This is a model prediction, not a live sensor reading.
        Do not invent units, safety thresholds, or emergencies.
        """

        try:
            response = ollama.chat(
                model="llama3.2:3b",
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            st.write(response["message"]["content"])

        except Exception as error:
            st.error(f"Could not connect to Ollama: {error}")
            st.info("Check that Ollama is running on your computer.")
