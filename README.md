# House Price Prediction API

## Project Overview
A machine learning regression project that predicts house prices based on property features using Linear Regression. The model is served through a REST API built with FastAPI. API requests and responses are also logged in MongoDB.

## Dataset
- **Dataset:** `housing_data.csv`
- **Features:** `area_sqft`, `bedrooms`, `bathrooms`, `age_years`
- **Target:** House price (in lakhs)

## Machine Learning Model
- **Algorithm:** Linear Regression
- **Train-test split:** 80:20

Linear Regression learns the relationship between house features and their prices. Generally, larger areas, more bedrooms and bathrooms can contribute to higher prices, while the age of a house may influence its price negatively. The model learns these relationships from the training data.

## Model Evaluation
The model was evaluated using the following metrics:

- **MAE:** 2.1636
- **RMSE:** 2.7204
- **R2 Score:** 0.9956

MAE and RMSE measure prediction error, while R2 measures how well the model explains variation in house prices. The R2 score indicates a strong fit on the test data.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/predict/house-price` | Predict house price from input features |
| GET | `/api/v1/predict/model-info` | Retrieve model information and evaluation metrics |

## Input Validation
The API validates input values using FastAPI. Invalid inputs return HTTP 422 responses.

## MongoDB Logging
API request and response details are logged in:
- **Database:** `house_price_prediction`
- **Collection:** `api_logs`

Logs include prediction requests, responses and validation errors.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- FastAPI
- MongoDB
- Uvicorn
- Postman

## Project Structure
- `housing_data.csv` – Dataset
- `train.py` – Model training and evaluation
- `main.py` – FastAPI application and prediction endpoint
- `regression_model.joblib` – Trained model
- `metrics.json` – Evaluation metrics
- `requirements.txt` – Project dependencies
- `postman_collection.json` – Postman API collection

## How to Run

### 1. Create a virtual environment
```bash
python -m venv venv
```

### 2. Activate virtual environment (Windows PowerShell)
```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model
```bash
python train.py
```

### 5. Start the API
```bash
uvicorn main:app --reload
```

### 6. Open API documentation
Visit:
http://127.0.0.1:8000/docs

## Screenshots
Screenshots of API testing in Postman and MongoDB request logging are included in the project.

## AI Assistance

ChatGPT was used as an AI assistant during the development of this project for guidance, debugging, API development, documentation, and testing support.

- [ChatGPT Project Development Conversation](https://chatgpt.com/share/6b0e87e4-df4c-83ec-ad0d-25fe4d61ac1e)
## Author
Rishika Modi
