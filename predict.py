import numpy as np
import joblib

# Load saved model
model = joblib.load("stock_model.pkl")

# Example values:
# Open, High, Low, Volume
sample_data = np.array([[150, 155, 148, 2000000]])

prediction = model.predict(sample_data)

print("Predicted Closing Price:", prediction[0])
