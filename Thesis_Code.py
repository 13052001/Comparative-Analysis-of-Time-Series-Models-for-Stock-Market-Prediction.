
import numpy as np
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller


# List of stocks
stocks = ['AAPL', 'TSLA', 'MSFT', 'GOOGL', 'AMZN']

# Fetching last 30 days of data from Yahoo Finance
start_date = '2023-12-31'
end_date = '2024-01-31'

data = yf.download(stocks, start=start_date, end=end_date, group_by='ticker', auto_adjust=True)

# Check the structure of the data for each stock and access the 'Adj Close' correctly
for stock in stocks:
    print(f"\nColumns for {stock}:")
    print(data[stock].columns)  # Display the column names for each stock

# Clean data with forward and backward propagation
cleaned_data = {}
for stock in stocks:
    adj_close_column = 'Adj Close' if 'Adj Close' in data[stock].columns else data[stock].columns[0]
    df = data[stock][adj_close_column].copy()
    df.fillna(method='ffill', inplace=True)  # Forward fill missing data
    df.fillna(method='bfill', inplace=True)  # Backward fill missing data
    cleaned_data[stock] = df


# Plot adjusted close prices for each stock
plt.figure(figsize=(14, 8))
for stock in stocks:
    plt.plot(cleaned_data[stock], label=stock)
plt.title('Adjusted Close Prices for Last 30 Days')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.show()


# Function to calculate simple moving average
def moving_average(df, window=10):
    return df.rolling(window=window).mean()

# Function to calculate weighted moving average
def weighted_moving_average(df, window=10):
    weights = np.arange(1, window + 1)
    wma = df.rolling(window).apply(lambda prices: np.dot(prices, weights) / weights.sum(), raw=True)
    return wma

# Calculate moving average and weighted moving average for each stock
ma_window = 10  # Window size for moving averages
moving_averages = {}
weighted_moving_averages = {}

for stock in stocks:
    moving_averages[stock] = moving_average(cleaned_data[stock], ma_window)
    weighted_moving_averages[stock] = weighted_moving_average(cleaned_data[stock], ma_window)

# Plot moving average and weighted moving average for each stock
for stock in stocks:
    plt.figure(figsize=(14, 8))
    plt.plot(cleaned_data[stock], label='Adjusted Close', color='blue')
    plt.plot(moving_averages[stock], label=f'{ma_window}-day MA', color='green')
    plt.plot(weighted_moving_averages[stock], label=f'{ma_window}-day WMA', color='orange')
    plt.title(f'{stock} - Moving Average and Weighted Moving Average')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.show()

split_data = {}

for stock in stocks:
    if not cleaned_data[stock].empty:  # Ensure the dataset is not empty
        split_data[stock] = train_test_split(cleaned_data[stock], test_size=0.3, shuffle=False)
    else:
        print(f"Warning: No data available for {stock}, skipping train-test split.")

# Train/test visualization for each stock
for stock in stocks:
    train, test = split_data[stock]

    # Plot train and test data
    plt.figure(figsize=(10, 6))
    plt.plot(train.index, train, label='Train Data', color='blue')
    plt.plot(test.index, test, label='Test Data', color='red')
    plt.title(f'{stock} - Train/Test Split')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.show()

# Function to perform ADF test
def adf_test(series):
    result = adfuller(series.dropna())  # Drop NaN values before testing
    print("ADF Test Results:")
    print(f"Test Statistic: {result[0]}")
    print(f"P-Value: {result[1]}")
    print("Critical Values:")
    for key, value in result[4].items():
        print(f"{key}: {value}")

    if result[1] < 0.05:
        print("The series is stationary (Reject H0).")
    else:
        print("The series is non-stationary (Fail to reject H0). Consider differencing (d=1).")

# Perform ADF test for each stock before ACF/PACF
for stock in stocks:
    print(f"\nPerforming ADF Test for {stock}:")
    adf_test(cleaned_data[stock])


# Plot ACF and PACF for differenced data
for stock in stocks:
    stock_data = cleaned_data[stock].dropna()
    max_lag = min(len(stock_data) // 2 - 1, 10)
    
    if max_lag < 1:
        print(f"Not enough data points for {stock} to plot ACF and PACF.")
        continue

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plot_acf(stock_data, lags=max_lag, ax=plt.gca())
    plt.title(f'{stock} - ACF after Differencing')
    
    plt.subplot(1, 2, 2)
    plot_pacf(stock_data, lags=max_lag, ax=plt.gca(), method='ywm')
    plt.title(f'{stock} - PACF after Differencing')
    
    plt.tight_layout()
    plt.show()



# Manually specifying ARIMA parameters (p, d, q) for each stock
manual_arima_params = {
    'AAPL': (3, 0, 3),
    'TSLA': (3, 0, 3),
    'MSFT': (4, 0, 4),
    'GOOGL': (3, 1, 3),
    'AMZN': (3, 1, 1)
}

arima_models = {}
arima_predictions = {}
arima_forecasts = {}
arima_results_summary = {}
arima_30day_predictions = {}
accuracy_metrics = {}

# Fit ARIMA model for each stock and calculate accuracy metrics
for stock in stocks:
    print(f"Running ARIMA for {stock}")
    train, test = train_test_split(cleaned_data[stock], test_size=0.3, shuffle=False)
    
    p, d, q = manual_arima_params[stock]
    print(f"Using ARIMA({p}, {d}, {q}) for {stock}")
    
    model = ARIMA(train, order=(p, d, q))  # Ensure d=1 for differenced data
    model_fit = model.fit()
    
    # Fit ARIMA model
    model = ARIMA(train, order=(p, d, q))
    model_fit = model.fit()
    predictions = model_fit.forecast(steps=len(test))
    forecasts = model_fit.forecast(steps=30)  # Forecast next 30 days

    # Calculate accuracy metrics (MAE, MSE, RMSE)
    mae = mean_absolute_error(test, predictions)
    mse = mean_squared_error(test, predictions)
    rmse = np.sqrt(mse)  # Calculating RMSE

    accuracy_metrics[stock] = {'MAE': mae, 'MSE': mse, 'RMSE': rmse}

    # Store results
    arima_models[stock] = model_fit
    arima_predictions[stock] = predictions
    arima_forecasts[stock] = forecasts
    arima_results_summary[stock] = model_fit.summary()

# Display ARIMA Model Results
for stock, summary in arima_results_summary.items():
    print(f"\nARIMA Model Summary for {stock}:")
    print(summary)

# Add a new dictionary to store 30-day predictions for all stocks
arima_30day_predictions = {}

# Predict 30 days ahead for each stock using their ARIMA models
for stock in stocks:
    print(f"\nPredicting next 30 days for {stock} using ARIMA")
    
    # Retrieve train data
    train, _ = split_data[stock]
    
    # Manually specifying (p, d, q) for the ARIMA model
    p, d, q = manual_arima_params[stock]
    
    # Fit the model again on the entire training data
    model = ARIMA(train, order=(p, d, q))
    model_fit = model.fit()
    
    # Forecast the next 30 days
    forecast_30 = model_fit.forecast(steps=30)
    arima_30day_predictions[stock] = forecast_30
    
    # Display results
    print(f"Next 30-day forecast for {stock}:")
    print(forecast_30)

# Optional: Visualize 30-day predictions
for stock in stocks:
    plt.figure(figsize=(10, 6))
    plt.plot(cleaned_data[stock], label="Historical Data")
    
    # Extract last date from historical data
    last_date = cleaned_data[stock].index[-1]
    
    # Create a date range for the forecast
    forecast_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=30)
    plt.plot(forecast_dates, arima_30day_predictions[stock], label="30-Day Forecast", color='orange')
    
    plt.title(f"30-Day ARIMA Forecasts for {stock}")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

# Compare 30-day forecasts against actual values (if available)
for stock in stocks:
    print(f"\nComparing 30-day forecast vs. actual values for {stock}")
    
    # Retrieve actual values for the forecast period (if available)
    actual_forecast_data = cleaned_data[stock].iloc[-21:]  # Match actual data length
    
    # Adjust the forecast to match the actual data length
    forecast_30 = arima_30day_predictions[stock][:len(actual_forecast_data)]
    
    # Plot actual vs. forecast
    plt.figure(figsize=(10, 6))
    plt.plot(actual_forecast_data.index, actual_forecast_data, label="Actual", color='blue')
    plt.plot(actual_forecast_data.index, forecast_30, label="Forecasted", color='orange')
    plt.title(f"{stock} - 30-Day Forecast vs Actual")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

    # Display as a DataFrame (optional)
    comparison_df = pd.DataFrame({'Actual': actual_forecast_data.values, 'Forecast': forecast_30.values})
    print(f"\n{stock} - Comparison of Actual vs Forecast:")
    print(comparison_df)

# Display accuracy metrics for each stock
for stock, metrics in accuracy_metrics.items():
    print(f"\nAccuracy metrics for {stock}:")
    print(f"MAE: {metrics['MAE']}")
    print(f"MSE: {metrics['MSE']}")
    print(f"RMSE: {metrics['RMSE']}")





import yfinance as yf
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
import random
import os


# Fix random seed for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

# Function to preprocess data for LSTM
def preprocess_data_for_lstm(data, look_back=60):
    scaler = MinMaxScaler(feature_range=(0, 2))
    scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))

    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i, 0])
        y.append(scaled_data[i, 0])

    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))  # Reshape for LSTM
    return X, y, scaler

# Function to build LSTM model
def build_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(units=100, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.3))
    model.add(LSTM(units=100, return_sequences=False))
    model.add(Dropout(0.3))
    model.add(Dense(units=1))  # Output layer
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# Function to calculate accuracy metrics
def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return mae, mse, rmse

# Set the seed for reproducibility
set_seed(42)

# Stock symbols
stock_symbols = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"]
look_back = 60
forecast_days = 30

lstm_models = {}
lstm_predictions = {}
lstm_scalers = {}
lstm_metrics = {}
lstm_forecasts = {}

# Process each stock
for stock in stock_symbols:
    print(f"\nRunning LSTM model for {stock}")

    # Download the data starting from 2020 until the end of 2023
    df = yf.download(stock, start="2020-01-01", end="2024-01-31")['Close'].dropna()

    # Split data: 80% for training, 20% for validation (up to October 2023)
    split_index = int(len(df) * 0.8)
    train_data = df[:split_index]
    test_data = df[split_index:]

    # Preprocess training data
    X_train, y_train, scaler = preprocess_data_for_lstm(train_data, look_back)

    # Preprocess testing data for validation (unseen data)
    X_test, y_test, _ = preprocess_data_for_lstm(test_data, look_back)

    # Build and train the LSTM model
    model = build_lstm_model((X_train.shape[1], 1))
    model.fit(X_train, y_train, epochs=100, batch_size=32, verbose=1)

    # Make predictions on the validation set (testing set)
    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)

    # Reverse scale the y_test for comparison
    y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1))

    # Calculate accuracy metrics for the validation set
    mae_val, mse_val, rmse_val = calculate_metrics(y_test_rescaled, predictions)
    lstm_metrics[stock] = {"MAE_Validation": mae_val, "MSE_Validation": mse_val, "RMSE_Validation": rmse_val}

    print(f"{stock} Validation Metrics: MAE={mae_val:.4f}, MSE={mse_val:.4f}, RMSE={rmse_val:.4f}")

    # Plot the train/test
    plt.figure(figsize=(10, 6))
    plt.plot(train_data.index, train_data, label="Training Data", color='blue')
    plt.plot(test_data.index, test_data, label="Testing Data", color='green')
    plt.title(f"{stock} - Train vs Test")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

    # Prepare input data for forecasting (last 30 days)
    recent_data = df[-look_back:]  # Get last 30 days of data for forecast
    forecast_input = scaler.transform(recent_data.values.reshape(-1, 1)).reshape(1, look_back, 1)

    # Generate predictions for the next 30 days
    forecast = []
    for _ in range(forecast_days):
        pred = model.predict(forecast_input)
        forecast.append(pred[0, 0])
        forecast_input = np.concatenate((forecast_input[:, 1:, :], pred.reshape(1, 1, 1)), axis=1)

    forecast = scaler.inverse_transform(np.array(forecast).reshape(-1, 1))
    lstm_forecasts[stock] = forecast

    # Generate future dates for forecasted period
    forecast_dates = pd.date_range("2024-01-31", periods=forecast_days)

    # Plot historical data and forecast
    plt.figure(figsize=(10, 6))
    plt.plot(df, label="Historical Data", color='blue')
    plt.plot(forecast_dates, forecast, label="Forecast (Jan 2024)", color='orange')
    plt.title(f"{stock} - January 2024 Forecast")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

# Fetch actual stock prices for January 2024 and compare with forecasted values
actual_values = {}
for stock in stock_symbols:
    print(f"\nFetching actual data for {stock} - January 2024")

    # Fetch the actual stock data for January 2024
    actual_data = yf.download(stock, start="2024-01-01", end="2024-01-31")['Close'].dropna()

    if len(actual_data) > 0:
        actual_values[stock] = actual_data.values
    else:
        print(f"No actual data available for {stock} in January 2024 yet.")

    # Compare predicted and actual values if available
    if stock in lstm_forecasts and stock in actual_values:
        predicted_values = lstm_forecasts[stock][:len(actual_values[stock])]

        # Calculate accuracy metrics for the forecasted period
        mae_forecast, mse_forecast, rmse_forecast = calculate_metrics(actual_values[stock], predicted_values)
        lstm_metrics[stock].update({"MAE_Forecast": mae_forecast, "MSE_Forecast": mse_forecast, "RMSE_Forecast": rmse_forecast})

        print(f"{stock} Forecast Metrics: MAE={mae_forecast:.4f}, MSE={mse_forecast:.4f}, RMSE={rmse_forecast:.4f}")

        # Plot predicted vs actual values for January 2024
        actual_dates = actual_data.index[:len(predicted_values)]
        plt.figure(figsize=(10, 6))
        plt.plot(actual_dates, actual_values[stock], label="Actual Prices", color='green')
        plt.plot(actual_dates, predicted_values, label="Predicted Prices", color='red')
        plt.title(f"{stock} - Predicted vs Actual (January 2024)")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.show()

print("\nComparison of predicted and actual values completed.")



import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import math
from sklearn.model_selection import train_test_split, GridSearchCV


# Function to preprocess data for XGBoost
def preprocess_data_for_xgboost(data, look_back=30):
    X, y = [], []
    for i in range(look_back, len(data)):
        X.append(data[i - look_back:i])
        y.append(data[i])
    return np.array(X), np.array(y)

# Parameters
look_back = 30
forecast_days = 30

xgboost_forecasts = {}
actual_values = {}
accuracy_metrics = {}

stock_symbols = ["AAPL", "TSLA", "MSFT", "GOOGL", "AMZN"]  # Add the stock symbols of your choice

for stock in stock_symbols:
    print(f"\nRunning XGBoost model for {stock}")

    # Download the stock data
    df = yf.download(stock, start="2021-01-01", end="2024-01-01")['Close'].dropna()

    # Scale the data for consistency
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df.values.reshape(-1, 1)).flatten()

    # Prepare the data for XGBoost
    X, y = preprocess_data_for_xgboost(scaled_data, look_back)

    # Split the data into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Hyperparameter tuning
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.7, 0.8, 1]
    }
    
    model = xgb.XGBRegressor(objective='reg:squarederror')
    grid_search = GridSearchCV(model, param_grid, cv=3, scoring='neg_mean_absolute_error', verbose=1)
    grid_search.fit(X_train, y_train)
    best_params = grid_search.best_params_

    # Create the XGBoost model
    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.1, max_depth=5)

    # Train the model
    model.fit(X_train, y_train)

    # Predict on the testing set
    predictions = model.predict(X_test)

    # Reverse scale the predictions
    predictions_rescaled = scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
    y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    # Plot train/test predictions
    plt.figure(figsize=(10, 6))
    plt.plot(df.index[:len(X_train)], scaler.inverse_transform(y_train.reshape(-1, 1)), label="Training Data", color='blue')
    plt.plot(df.index[len(X_train):len(X_train) + len(X_test)], y_test_rescaled, label="Testing Data", color='green')
    plt.title(f"{stock} - Train vs Test")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

    # Prepare the data for forecasting (last 60 days)
    forecast_input = scaled_data[-look_back:]

    # Generate 30-day forecast
    forecast = []
    for _ in range(forecast_days):
        pred = model.predict(forecast_input.reshape(1, -1))[0]
        forecast.append(pred)
        forecast_input = np.append(forecast_input[1:], pred)

    forecast = scaler.inverse_transform(np.array(forecast).reshape(-1, 1)).flatten()
    xgboost_forecasts[stock] = forecast

    # Generate future dates for forecast
    forecast_dates = pd.date_range("2024-01-01", periods=forecast_days)

    # Plot historical data and forecast
    plt.figure(figsize=(10, 6))
    plt.plot(df, label="Historical Data", color='blue')
    plt.plot(forecast_dates, forecast, label="XGBoost Forecast (Jan 2024)", color='orange')
    plt.title(f"{stock} - January 2024 Forecast")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

# Compare actual and predicted values for January 2024
for stock in stock_symbols:
    print(f"\nComparing XGBoost predictions with actual values for {stock}")

    # Fetch the actual stock data for January 2024
    actual_data = yf.download(stock, start="2024-01-01", end="2024-01-31")['Close'].dropna()

    if len(actual_data) > 0:
        actual_values[stock] = actual_data.values

        # Compare predicted and actual values
        predicted_values = xgboost_forecasts[stock][:len(actual_data)]

        # Calculate accuracy metrics for forecast vs actual data
        mae_forecast = mean_absolute_error(actual_data.values, predicted_values)
        mse_forecast = mean_squared_error(actual_data.values, predicted_values)
        rmse_forecast = math.sqrt(mse_forecast)

        # Store forecast accuracy metrics
        accuracy_metrics[stock] = {
            'Forecast MAE': mae_forecast,
            'Forecast MSE': mse_forecast,
            'Forecast RMSE': rmse_forecast
        }

        print(f"Forecast Metrics for {stock}:")
        print(f"MAE: {mae_forecast}")
        print(f"MSE: {mse_forecast}")
        print(f"RMSE: {rmse_forecast}")

        # Plot actual vs. predicted values
        plt.figure(figsize=(10, 6))
        plt.plot(actual_data.index, actual_data.values, label="Actual Prices", color='green')
        plt.plot(actual_data.index, predicted_values, label="Predicted Prices", color='red')
        plt.title(f"{stock} - Predicted vs Actual (January 2024)")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.show()

# Display the accuracy metrics
print("\nAccuracy Metrics for All Stocks:")
for stock, metrics in accuracy_metrics.items():
    print(f"\n{stock}:")
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value}")






import numpy as np
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math

# Function to calculate accuracy metrics
def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)
    return mae, mse, rmse

# Initialize dictionaries to store the results
forecast_comparison = {
    "ARIMA": {},
    "LSTM": {},
    "XGBoost": {}
}
accuracy_metrics = {
    "ARIMA": {},
    "LSTM": {},
    "XGBoost": {}
}

# Assuming the forecasts for each model (ARIMA, LSTM, XGBoost) have already been generated
# and stored in arima_forecasts, lstm_forecasts, and xgboost_forecasts respectively.

stock_symbols = ["AAPL", "TSLA", "MSFT", "GOOGL", "AMZN"]  # Add your stock symbols

# Loop through each stock symbol and compare the forecasts
for stock in stock_symbols:
    print(f"\nComparing models for {stock}:")

    # Fetch actual data for January 2024
    actual_data = yf.download(stock, start="2024-01-01", end="2024-01-31")['Close'].dropna()

    # Fetch ARIMA forecast for the stock (predicted 30 days)
    arima_forecast = arima_30day_predictions[stock][:len(actual_data)]

    # Fetch LSTM forecast for the stock (predicted 30 days)
    lstm_forecast = lstm_forecasts[stock][:len(actual_data)]

    # Fetch XGBoost forecast for the stock (predicted 30 days)
    xgboost_forecast = xgboost_forecasts[stock][:len(actual_data)]

    # Store forecasts for comparison (optional, for visualization purposes)
    forecast_comparison["ARIMA"][stock] = arima_forecast
    forecast_comparison["LSTM"][stock] = lstm_forecast
    forecast_comparison["XGBoost"][stock] = xgboost_forecast

    # Calculate metrics for each model
    arima_mae, arima_mse, arima_rmse = calculate_metrics(actual_data.values, arima_forecast)
    lstm_mae, lstm_mse, lstm_rmse = calculate_metrics(actual_data.values, lstm_forecast)
    xgboost_mae, xgboost_mse, xgboost_rmse = calculate_metrics(actual_data.values, xgboost_forecast)

    # Store accuracy metrics for each model
    accuracy_metrics["ARIMA"][stock] = {"MAE": arima_mae, "MSE": arima_mse, "RMSE": arima_rmse}
    accuracy_metrics["LSTM"][stock] = {"MAE": lstm_mae, "MSE": lstm_mse, "RMSE": lstm_rmse}
    accuracy_metrics["XGBoost"][stock] = {"MAE": xgboost_mae, "MSE": xgboost_mse, "RMSE": xgboost_rmse}

    # Display accuracy metrics
    print(f"\nAccuracy metrics for {stock}:")
    print(f"ARIMA - MAE: {arima_mae:.4f}, MSE: {arima_mse:.4f}, RMSE: {arima_rmse:.4f}")
    print(f"LSTM - MAE: {lstm_mae:.4f}, MSE: {lstm_mse:.4f}, RMSE: {lstm_rmse:.4f}")
    print(f"XGBoost - MAE: {xgboost_mae:.4f}, MSE: {xgboost_mse:.4f}, RMSE: {xgboost_rmse:.4f}")

    # Plot actual vs forecasted values for each model
    plt.figure(figsize=(12, 8))
    plt.plot(actual_data.index, actual_data.values, label="Actual Prices", color='black', linewidth=2)
    plt.plot(actual_data.index, arima_forecast, label="ARIMA Forecast", color='orange', linestyle='--')
    plt.plot(actual_data.index, lstm_forecast, label="LSTM Forecast", color='blue', linestyle='--')
    plt.plot(actual_data.index, xgboost_forecast, label="XGBoost Forecast", color='green', linestyle='--')
    plt.title(f"{stock} - Actual vs Forecasted Prices (ARIMA, LSTM, XGBoost)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

# Summary of the performance metrics for each model
for stock in stock_symbols:
    print(f"\nSummary of accuracy metrics for {stock}:")
    print(f"ARIMA: {accuracy_metrics['ARIMA'][stock]}")
    print(f"LSTM: {accuracy_metrics['LSTM'][stock]}")
    print(f"XGBoost: {accuracy_metrics['XGBoost'][stock]}")


