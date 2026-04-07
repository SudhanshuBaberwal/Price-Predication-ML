import pandas as pd
import matplotlib.pyplot as plt

from config import TRAIN_PATH, TARGET_COLUMN
from utils.preprocessing import clean_data, split_features_target
from utils.evaluation import evaluate_model

from models.random_forest import train_random_forest

# ================== LOAD + CLEAN ==================

df = pd.read_csv(TRAIN_PATH)

# 🔥 LIMIT DATA (avoid crash)
df = df.head(5000)

df = clean_data(df)

# ================== ML PIPELINE ==================

# Sort by time
df = df.sort_values(["year", "month", "day"])

# Time-based split
split_index = int(len(df) * 0.8)
train_df = df[:split_index]
test_df = df[split_index:]

# Split
X_train, y_train = split_features_target(train_df, TARGET_COLUMN)
X_test, y_test = split_features_target(test_df, TARGET_COLUMN)

# Train (lightweight)
rf_model = train_random_forest(X_train, y_train)

# Predict
y_pred = rf_model.predict(X_test)

# Evaluate
print("\nRandom Forest:", evaluate_model(y_test, y_pred))

# Feature Importance
importance = rf_model.feature_importances_
features = X_train.columns

feature_importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print("\nTop Features:\n", feature_importance_df.head())

# Plot ML result
plt.figure(figsize=(8,4))
plt.plot(y_test.values, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.legend()
plt.title("ML Prediction")
plt.show()


# ================== LIGHT FORECAST (ARIMA ONLY) ==================

from models.arima_model import train_arima_model, forecast_future

# Create separate copy (safe)
ts_df = df.copy()

ts_df['Date'] = pd.to_datetime(ts_df[['year', 'month', 'day']])
ts_df = ts_df.sort_values('Date')
ts_df.set_index('Date', inplace=True)

ts_data = ts_df[TARGET_COLUMN]

# Train ARIMA (lightweight)
arima_model = train_arima_model(ts_data)

future_steps = 10   # 🔥 reduced for speed
forecast = forecast_future(arima_model, steps=future_steps)

print("\nFuture Forecast (Next 10 steps):\n", forecast)

# Plot forecast
plt.figure(figsize=(8,4))

plt.plot(ts_data.values, label="Actual")

plt.plot(
    range(len(ts_data), len(ts_data)+future_steps),
    forecast,
    label="Forecast"
)

plt.legend()
plt.title("Future Forecast (ARIMA)")
plt.show()