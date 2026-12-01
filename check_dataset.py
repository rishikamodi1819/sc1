
import pandas as pd

# Load the CSV dataset
data = pd.read_csv("housing_data.csv")

# Display the complete dataset
print("\n========== HOUSING DATASET ==========\n")
print(data.to_string(index=False))

# Display dataset information
print("\n========== DATASET INFORMATION ==========\n")
print(data.info())

# Display number of rows and columns
print("\n========== DATASET SHAPE ==========\n")
print("Rows:", data.shape[0])
print("Columns:", data.shape[1])

# Check missing values
print("\n========== MISSING VALUES ==========\n")
print(data.isnull().sum())

# Display statistical summary
print("\n========== STATISTICAL SUMMARY ==========\n")
print(data.describe())
