
import pmdarima as pm

def train_sarima_model(series):
    model = pm.auto_arima(
        series,
        seasonal=True,
        m=12,              # monthly seasonality (change if needed)
        d=None,
        D=1,
        trace=False,
        error_action='ignore',
        suppress_warnings=True,
        stepwise=True
    )
    return model


def forecast_future(model, steps=30):
    forecast = model.forecast(steps=steps)
    return forecast.values   # IMPORTANT