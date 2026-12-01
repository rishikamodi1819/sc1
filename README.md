
# House Price Prediction API

## Project Overview
A machine learning regression project that predicts house prices based on property features using Linear Regression and FastAPI.

## Dataset
- Dataset: housing_data.csv
- Features: area_sqft, bedrooms, bathrooms, age_years
- Target: House price

## Machine Learning Model
- Algorithm: Linear Regression
- Train-test split: 80:20

## Model Evaluation
- MAE: 2.1636
- RMSE: 2.7204
- R2 Score: 0.9956

## API Endpoints
- POST /api/v1/predict/house-price
- GET /api/v1/predict/model-info

## Technologies Used
- Python
- Pandas
- Scikit-learn
- FastAPI
- MongoDB
- Uvicorn

## MongoDB Logging
API requests and responses are logged in the api_logs collection of the house_price_prediction database.

## How to Run

1. Install the dependencies:
   pip install -r requirements.txt

2. Start the API:
   uvicorn main:app --reload

3. Open API documentation:
   http://127.0.0.1:8000/docs
