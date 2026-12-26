# Intelligent Environmental Monitoring System

## Project Overview
An integrated machine learning and Large Language Model (LLM) framework for environmental prediction and AI-generated explanations.

## Technologies Used
- Python
- XGBoost
- Streamlit
- Ollama
- Llama 3.2
- Pandas
- Scikit-learn

## Key Features
- Environmental sensor data input
- Data preprocessing using a trained imputer
- CO(GT) prediction using XGBoost
- AI-generated explanations using Llama 3.2
- Interactive Streamlit dashboard

## Machine Learning Performance
- Mean Absolute Error (MAE): 0.3912
- Root Mean Squared Error (RMSE): 0.5634
- R² Score: 82.44%

## Dataset
Air Quality UCI Dataset.

## How to Run Locally
1. Install the required Python packages:
   `pip install -r requirements.txt`
2. Ensure Ollama is installed and running.
3. Download the Llama model:
   `ollama pull llama3.2:3b`
4. Run the application:
   `python -m streamlit run app.py`

## Important Note
The current application uses sample sensor inputs. Predictions are model estimates, not live sensor readings or verified safety assessments.