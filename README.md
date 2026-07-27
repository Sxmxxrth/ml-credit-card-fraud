# 💳 Credit Card Fraud Detection (XGBoost + FastAPI)

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-00a393.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-blueviolet.svg)

A professional Machine Learning Operations (MLOps) project demonstrating real-time anomaly detection for credit card transactions. The backend serves an Extreme Gradient Boosting (XGBoost) model via a high-performance REST API.

## 🚀 Features
- **XGBoost Algorithm**: Optimized for highly imbalanced datasets (e.g., 99.8% normal, 0.2% fraud) using the `scale_pos_weight` parameter.
- **FastAPI Backend**: Provides asynchronous, production-ready REST endpoints for ingesting transaction data and returning fraud probability.
- **Pydantic Validation**: Ensures strict data typing for incoming transaction payloads.

## 🛠️ Installation & Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/Sxmxxrth/ml-credit-card-fraud.git
   cd ml-credit-card-fraud
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the API server:
   ```bash
   uvicorn api:app --reload
   ```
4. View the interactive API documentation at: `http://localhost:8000/docs`

## 📡 Testing the API

You can test the endpoint using `curl` or by visiting the Swagger UI.

```bash
curl -X 'POST' \
  'http://localhost:8000/predict-fraud' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "transaction_id": "TXN-908123",
  "amount": 2500.50,
  "time": 1023,
  "V1": -1.3,
  "V2": 2.4,
  "V3": -3.1,
  "V4": 1.1,
  "V5": -0.5
}'
```



## 📁 Production Directory Structure

```text
📁 ml-credit-card-fraud/
├── 📄 README.md
├── 📁 config/
│   └── 📄 settings.yaml
├── 📄 requirements.txt
├── 📁 src/
│   ├── 📄 __init__.py
│   ├── 📄 api.py
│   ├── 📄 features.py
│   └── 📄 xgboost_model.py
└── 📁 tests/
    ├── 📄 __init__.py
    └── 📄 test_smoke.py
```

## 🧪 Running Automated Tests

To run the automated production test suite, execute:

```bash
pytest tests/  # or python -m unittest discover -s tests
```
## 📝 License
MIT License
