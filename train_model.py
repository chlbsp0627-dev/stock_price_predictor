import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("stock_data.csv")

print("Total rows in dataset:", len(df))

# Features and target
X = df[["Open", "High", "Low", "Volume"]]
y = df["Close"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)

print("\nModel Evaluation")
print("-" * 30)
print("Mean Squared Error (MSE):", mse)

# R² requires at least 2 test samples
if len(y_test) >= 2:
    r2 = r2_score(y_test, y_pred)
    print("R² Score:", r2)
else:
    print("R² Score: Cannot be calculated (test set has less than 2 samples)")

# Save model
joblib.dump(model, "stock_model.pkl")
print("\nModel saved as stock_model.pkl")

# Show predictions
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nSample Predictions:")
print(results.head())
