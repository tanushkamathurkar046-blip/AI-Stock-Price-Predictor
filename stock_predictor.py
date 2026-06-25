import pandas as pd
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("tesla_stock.csv")

# First 5 rows
print(df.head())

# Dataset Information
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

plt.figure(figsize=(12,6))
plt.plot(df['Close'])
plt.title("Tesla Closing Stock Price")
plt.xlabel("Days")
plt.ylabel("Closing Price")
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Features
X = df[['Open', 'High', 'Low', 'Volume']]

# Target
y = df['Close']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LinearRegression()

# Training
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Evaluation
print("\nMean Absolute Error:")
print(mean_absolute_error(y_test, predictions))

print("\nR2 Score:")
print(r2_score(y_test, predictions))

plt.figure(figsize=(10,5))

plt.plot(y_test.values[:100], label="Actual Price")
plt.plot(predictions[:100], label="Predicted Price")

plt.title("Actual vs Predicted Tesla Stock Prices")
plt.xlabel("Data Points")
plt.ylabel("Stock Price")
plt.legend()

plt.savefig("actual_vs_predicted.png")
plt.show()

# User Input Prediction

open_price = float(input("Enter Open Price: "))
high_price = float(input("Enter High Price: "))
low_price = float(input("Enter Low Price: "))
volume = float(input("Enter Volume: "))

input_data = pd.DataFrame({
    'Open': [open_price],
    'High': [high_price],
    'Low': [low_price],
    'Volume': [volume]
})

prediction = model.predict(input_data)

print("\nPredicted Closing Price:")
print(prediction[0])

import joblib

joblib.dump(model, "stock_model.pkl")
print("Model Saved Successfully!")