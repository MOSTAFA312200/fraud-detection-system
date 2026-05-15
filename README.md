\# Fraud Detection System

Machine Learning fraud detection system using XGBoost and FastAPI.

## Features
- Fraud prediction API
- XGBoost model
- FastAPI backend
- Input validation
- Error handling
- Logging
- Threshold-based prediction

## How to Run the Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the API

```bash
python -m uvicorn api.app:app --reload
```

### 3. Open Swagger UI

http://127.0.0.1:8000/docs