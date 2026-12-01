
import json
import time
from datetime import datetime, timezone

import joblib
import pandas as pd

from pymongo import MongoClient
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from starlette.responses import Response

# Create the FastAPI application
app = FastAPI(
    title="House Price Prediction API",
    description="API to predict residential house prices using Machine Learning",
    version="1.0.0"
)

# Connect to the local MongoDB server
mongo_client = MongoClient(
    "mongodb://localhost:27017",
    serverSelectionTimeoutMS=2000
)

# Create a separate database for the house price project
mongo_db = mongo_client["house_price_prediction"]

# Select the collection for API request logs
api_logs = mongo_db["api_logs"]

# Middleware to log API requests and responses in MongoDB
@app.middleware("http")
async def log_api_requests(request: Request, call_next):

    start_time = time.perf_counter()

    # Read request body
    body = await request.body()

    async def receive():
        return {
            "type": "http.request",
            "body": body,
            "more_body": False
        }

    request._receive = receive

    try:
        request_payload = json.loads(body) if body else {}
    except Exception:
        request_payload = {}

    # Process the API request
    response = await call_next(request)

    # Read response body
    response_body = b""
    async for chunk in response.body_iterator:
        response_body += chunk

    try:
        response_payload = json.loads(response_body.decode())
    except Exception:
        response_payload = {
            "response": response_body.decode(errors="replace")
        }

    response_time = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    # Create log document
    log_document = {
        "endpoint": request.url.path,
        "method": request.method,
        "client_ip": request.client.host if request.client else "unknown",
        "request_payload": request_payload,
        "response_payload": response_payload,
        "status_code": response.status_code,
        "response_time_ms": response_time,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    # Save log in MongoDB
    try:
        api_logs.insert_one(log_document)
    except Exception as error:
        print("MongoDB logging error:", error)

    # Return the original response content
    return Response(
        content=response_body,
        status_code=response.status_code,
        headers={
            key: value
            for key, value in response.headers.items()
            if key.lower() not in ("content-length", "transfer-encoding")
        },
        media_type=response.media_type
    )

# Load the trained ML model
model = joblib.load("regression_model.joblib")


# Load model evaluation metrics
with open("metrics.json", "r") as file:
    metrics = json.load(file)


# Define input validation rules
class HouseInput(BaseModel):
    """Validate house details received from the user."""

    area_sqft: float = Field(gt=200, allow_inf_nan=False)
    bedrooms: int = Field(ge=1, le=10)
    bathrooms: int = Field(ge=1, le=10)
    age_years: float = Field(ge=0, allow_inf_nan=False)


@app.get("/")
def home():
    """Display a welcome message to confirm the API is running."""

    return {
        "message": "Welcome to House Price Prediction API",
        "status": "running"
    }


@app.post("/api/v1/predict/house-price")
def predict_house_price(house: HouseInput):
    """Predict house price using the trained Linear Regression model."""

    # Start measuring prediction processing time
    start_time = time.perf_counter()

    # Convert user input into a DataFrame
    input_data = pd.DataFrame([{
        "area_sqft": house.area_sqft,
        "bedrooms": house.bedrooms,
        "bathrooms": house.bathrooms,
        "age_years": house.age_years
    }])

    # Predict house price
    prediction = model.predict(input_data)[0]

    # Round predicted price to two decimal places
    predicted_price = round(float(prediction), 2)

    # Calculate processing time in milliseconds
    processing_time = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    return {
        "status": "success",
        "input_features": house.model_dump(),
        "predicted_price_lakhs": predicted_price,
        "currency": "INR (Lakhs)",
        "processing_time_ms": processing_time
    }


@app.get("/api/v1/predict/model-info")
def get_model_info():
    """Return model algorithm, coefficients, intercept and evaluation metrics."""

    return {
        "algorithm": metrics["algorithm"],
        "features": metrics["features"],
        "target": metrics["target"],
        "coefficients": model.coef_.tolist(),
        "intercept": float(model.intercept_),
        "metrics": {
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "r2_score": metrics["r2_score"]
        }
    }
