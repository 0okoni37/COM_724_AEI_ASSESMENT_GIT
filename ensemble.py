import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from Data_Understanding import imputed_raw_crypto_data

def ensembled_method():
    st.markdown("            ") 
    st.markdown("            ") 
    st.title("Crypto Time Series Forecasting with ensembled model( arima and holt winter)")

    # Extract relevant columns
    crypto_close_columns = [col for col in imputed_raw_crypto_data.columns if 'Close' in col]
    crypto_selected_columns = ['Date'] + crypto_close_columns
    data_for_ensemble = imputed_raw_crypto_data[crypto_selected_columns].copy()

    # Clean column names
    data_for_ensemble.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)

    # Select specific cryptocurrencies in your list
    selected_cryptos = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    available_cols = [col for col in selected_cryptos if col in data_for_ensemble.columns]
    data_for_ensemble= data_for_ensemble[['Date'] + available_cols]

    # Set 'Date' as datetime index
    data_for_ensemble['Date'] = pd.to_datetime(data_for_ensemble['Date'])
    data_for_ensemble.set_index('Date', inplace=True)

    # Let user select variable
    chosen_variable = st.selectbox("Select Cryptocurrency for use in analysis, model training and test:", available_cols)

    series = data_for_ensemble[chosen_variable].dropna()

    # Split into training and test sets
    train_ratio = 0.8
    split_index = int(len(series) * train_ratio)
    train_series = series.iloc[:split_index]
    test_series = series.iloc[split_index:]

    # Fit Holt-Winters
    hw_model = ExponentialSmoothing(train_series, trend='add', seasonal=None, initialization_method='estimated')
    hw_fit = hw_model.fit()
    hw_forecast = hw_fit.forecast(steps=len(test_series))

    # Initialize a placeholder for ARIMA forecast
    arima_forecast = None

    # Add a button to fit ARIMA
    if st.button("CLICK BUTTON TO FIT ENSEMBLE MODEL"):
        with st.spinner("Fitting Ensembled model..."):
            arima_model = ARIMA(train_series, order=(5,1,0))
            arima_fit = arima_model.fit()
            arima_forecast = arima_fit.forecast(steps=len(test_series))

        # Proceed if ARIMA forecast is available
        if arima_forecast is not None:
            # Ensemble forecast
            ensemble_forecast = (hw_forecast + arima_forecast) / 2

            # Error metrics
            mse = mean_squared_error(test_series, ensemble_forecast)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(test_series, ensemble_forecast)

            # Display results
            st.markdown(" ")
            st.markdown("---")  
            st.write("### Model Evaluation on test data set")
            st.write(f"**Mean Absolute Error (MAE):** {mae:.2f}")
            st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")
            st.write(f"**Root Mean Squared Error (RMSE):** {rmse:.2f}")

            # Plot actual vs forecast
            fig, ax = plt.subplots(figsize=(12,6))
            ax.plot(test_series.index, test_series, label='Actual')
            ax.plot(test_series.index, ensemble_forecast, label='Ensemble Forecast', linestyle='--')
            ax.legend()
            ax.set_title('Ensemble Forecast vs Actual')
            ax.set_xlabel('Date')
            ax.set_ylabel(chosen_variable)
            st.pyplot(fig)
