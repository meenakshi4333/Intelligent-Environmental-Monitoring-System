import joblib
import ollama
import pandas as pd

print("Loading XGBoost model...")

# Load saved model and imputer
xgb_model = joblib.load("xgboost_co_model.pkl")
imputer = joblib.load("co_imputer.pkl")

print("Models loaded successfully!")

# Sample environmental sensor readings
sensor_data = {
    "PT08.S1(CO)": 1000,
    "C6H6(GT)": 5.0,
    "PT08.S2(NMHC)": 900,
    "NOx(GT)": 150,
    "PT08.S3(NOx)": 1000,
    "NO2(GT)": 80,
    "PT08.S4(NO2)": 1000,
    "PT08.S5(O3)": 900,
    "T": 25,
    "RH": 50,
    "AH": 1.0
}

# Convert to DataFrame
input_data = pd.DataFrame([sensor_data])

# Handle missing values
input_data = imputer.transform(input_data)

# XGBoost prediction
predicted_co = xgb_model.predict(input_data)[0]

print("\nPredicted CO Level:", round(float(predicted_co), 3))

# Ask Llama 3.2 to explain the prediction
prompt = f"""
You are an environmental monitoring AI assistant.

Project context:
CO(GT) means Carbon Monoxide concentration measured
by an air-quality monitoring sensor.

XGBoost model prediction:
Predicted CO measurement = {predicted_co:.3f}

Your task:
1. Explain what this prediction represents.
2. Explain why monitoring carbon monoxide is important.
3. Write a short, clear environmental monitoring message.

Important rules:
- This is a model prediction, not a live sensor reading.
- Do not call it a gas turbine measurement.
- Do not invent units or safety thresholds.
- Do not declare an emergency without validated evidence.
- Use simple English.
"""

print("\nGenerating AI explanation...")

response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

print("\nAI Generated Explanation:")
print(response["message"]["content"])