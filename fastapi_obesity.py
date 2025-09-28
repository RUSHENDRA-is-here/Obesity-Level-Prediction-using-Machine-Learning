from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np
from xgboost import XGBClassifier
import sklearn
import xgboost
import sys

# Print library versions for debugging
print(f"Python version: {sys.version}")
print(f"scikit-learn version: {sklearn.__version__}")
print(f"XGBoost version: {xgboost.__version__}")

# Initialize FastAPI app
app = FastAPI(title="Obesity Prediction API")

# Load model and preprocessors
model = XGBClassifier()
model.load_model('xgboost_obesity_model.json')
label_encoders = joblib.load('label_encoders.pkl')
scaler = joblib.load('scaler.pkl')

# Define input data model
class ObesityInput(BaseModel):
    Gender: str
    Age: int
    Height: float
    Weight: float
    family_history_with_overweight: str
    FAVC: str
    FCVC: int
    NCP: int
    CAEC: str
    SMOKE: str
    CH2O: float
    SCC: str
    FAF: float
    TUE: float
    CALC: str
    MTRANS: str

# Define valid categories for categorical variables
VALID_CATEGORIES = {
    'Gender': ['Female', 'Male'],
    'family_history_with_overweight': ['no', 'yes'],
    'FAVC': ['no', 'yes'],
    'CAEC': ['no', 'Sometimes', 'Frequently', 'Always'],
    'SMOKE': ['no', 'yes'],
    'SCC': ['no', 'yes'],
    'CALC': ['no', 'Sometimes', 'Frequently', 'Always'],
    'MTRANS': ['Public_Transportation', 'Walking', 'Automobile', 'Motorbike', 'Bike']
}

@app.post("/predict")
async def predict_obesity(input_data: ObesityInput):
    try:
        # Convert input to dictionary
        data = input_data.dict()

        # Validate categorical inputs
        for field, value in data.items():
            if field in VALID_CATEGORIES:
                if value not in VALID_CATEGORIES[field]:
                    raise HTTPException(status_code=400, detail=f"Invalid value for {field}: {value}. Must be one of {VALID_CATEGORIES[field]}")

        # Create DataFrame from input
        input_df = pd.DataFrame([data])

        # Encode categorical variables
        categorical_columns = ['Gender', 'family_history_with_overweight', 'FAVC', 'CAEC', 'SMOKE', 'SCC', 'CALC', 'MTRANS']
        for col in categorical_columns:
            input_df[col] = label_encoders[col].transform(input_df[col])

        # Scale numerical features
        numerical_columns = ['Age', 'Height', 'Weight', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
        input_df[numerical_columns] = scaler.transform(input_df[numerical_columns])

        # Make prediction
        prediction = model.predict(input_df)[0]
        predicted_class = label_encoders['NObeyesdad'].inverse_transform([prediction])[0]

        return {"prediction": predicted_class}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "Obesity Prediction API. Use /predict endpoint to make predictions."}