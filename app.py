import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from config import TRAIN_PATH, TARGET_COLUMN
from utils.preprocessing import clean_data, split_features_target
from models.random_forest import train_random_forest
from models.arima_model import train_arima_model, forecast_future


st.set_page_config(page_title="Price Forecast Dashboard", layout="wide")

st.title("📈 Price Forecasting Dashboard")

# ================== LOAD DATA ==================
df = pd.read_csv(TRAIN_PATH)
df = df.head(5000)  # optimized
df = clean_data(df)

# ================== DATA PREVIEW ==================
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# ================== ML SECTION ==================
st.subheader("🤖 Machine Learning Model (Random Forest)")

df = df.sort_values(["year", "month", "day"])

split_index = int(len(df) * 0.8)
train_df = df[:split_index]
test_df = df[split_index:]

X_train, y_train = split_features_target(train_df, TARGET_COLUMN)
X_test, y_test = split_features_target(test_df, TARGET_COLUMN)

rf_model = train_random_forest(X_train, y_train)

y_pred = rf_model.predict(X_test)

# Plot ML prediction
fig1, ax1 = plt.subplots()
ax1.plot(y_test.values, label="Actual")
ax1.plot(y_pred, label="Predicted")
ax1.legend()
ax1.set_title("ML Prediction")

st.pyplot(fig1)

# ================== FORECAST SECTION ==================
st.subheader("🔮 Future Forecast (ARIMA)")

# Time series prep
ts_df = df.copy()
ts_df['Date'] = pd.to_datetime(ts_df[['year', 'month', 'day']])
ts_df = ts_df.sort_values('Date')
ts_df.set_index('Date', inplace=True)

ts_data = ts_df[TARGET_COLUMN]

# Slider for future steps
steps = st.slider("Select Forecast Steps", 5, 30, 10)

# Train ARIMA
model = train_arima_model(ts_data)

forecast = forecast_future(model, steps=steps)

# Plot forecast
fig2, ax2 = plt.subplots()

ax2.plot(ts_data.values, label="Actual")

ax2.plot(
    range(len(ts_data), len(ts_data)+steps),
    forecast,
    label="Forecast"
)

ax2.legend()
ax2.set_title("Future Forecast")

st.pyplot(fig2)

# ================== OUTPUT ==================
st.subheader("📌 Forecast Values")
st.write(forecast)