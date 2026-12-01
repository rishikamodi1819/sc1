
import pandas as pd
import numpy as np
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_dataset():
    """Load the housing dataset from the CSV file."""
    data = pd.read_csv("housing_data.csv")
    return data


def train_model():
    """Train a Linear Regression model and evaluate its performance."""

    # Load dataset
    data = load_dataset()

    # Select input features
    X = data[["area_sqft", "bedrooms", "bathrooms", "age_years"]]

    # Select target variable
    y = data["price_lakhs"]

    # Split dataset into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Create and train the Linear Regression model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict prices for test data
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    # Display evaluation results
    print("Model Training Completed!")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    # Save trained model
    joblib.dump(model, "regression_model.joblib")

    # Save evaluation metrics
    metrics = {
        "algorithm": "LinearRegression",
        "features": ["area_sqft", "bedrooms", "bathrooms", "age_years"],
        "target": "price_lakhs",
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
        "r2_score": round(float(r2), 4)
    }

    with open("metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("Model saved successfully!")
    print("Metrics saved successfully!")


if __name__ == "__main__":
    train_model()
