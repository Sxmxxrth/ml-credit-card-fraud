from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.datasets import make_classification
import json

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time anomaly detection API using XGBoost.",
    version="1.0.0"
)

# In a real scenario, you would load a pre-trained model:
# bst = xgb.Booster()
# bst.load_model("xgb_model.json")
# For this professional template, we will train a mock model on startup.

def train_mock_model():
    print("Training XGBoost mock model...")
    # Simulate a highly imbalanced credit card dataset
    X, y = make_classification(n_samples=10000, n_features=15, n_informative=5, 
                               weights=[0.99, 0.01], random_state=42)
    
    # Calculate scale_pos_weight for XGBoost to handle the imbalance
    scale_pos_weight = (len(y) - sum(y)) / sum(y)
    
    dtrain = xgb.DMatrix(X, label=y)
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'scale_pos_weight': scale_pos_weight,
        'max_depth': 4,
        'eta': 0.1
    }
    bst = xgb.train(params, dtrain, num_boost_round=50)
    print("Model trained successfully.")
    return bst

model = train_mock_model()

class Transaction(BaseModel):
    transaction_id: str
    amount: float
    time: float
    # Anonymized features from PCA (common in fraud datasets like Kaggle's)
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float

@app.get("/")
def read_root():
    return {"status": "online", "message": "Credit Card Fraud Detection API is running."}

@app.post("/predict-fraud")
def predict_fraud(transaction: Transaction):
    try:
        # Convert Pydantic model to dict and then to a dummy row format
        # In reality, you'd map these exactly to your model's 15 features
        # Here we mock the 15 features by padding the input
        input_data = [
            transaction.amount, transaction.time, transaction.V1, transaction.V2, 
            transaction.V3, transaction.V4, transaction.V5
        ]
        # Pad remaining features with 0 to match the 15 features of our mock model
        padded_features = input_data + [0.0] * 8
        
        # Prepare for XGBoost
        dtest = xgb.DMatrix(np.array([padded_features]))
        
        # Predict probability
        probability = float(model.predict(dtest)[0])
        
        # Threshold for fraud (usually tuned via Precision-Recall curve)
        is_fraud = probability > 0.85
        
        return {
            "transaction_id": transaction.transaction_id,
            "fraud_probability": round(probability, 4),
            "is_fraud": is_fraud,
            "risk_level": "CRITICAL" if is_fraud else "LOW"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))