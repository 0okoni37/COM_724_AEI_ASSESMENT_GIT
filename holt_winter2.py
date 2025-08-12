import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from Data_Understanding import imputed_raw_crypto_data

def holt_winter():
    st.markdown("            ")
    st.markdown("            ")
    st.title("Crypto Time Series Forecasting with Holt-Winters")

    # 1. Extract relevant columns
    crypto_close_columns = [col for col in imputed_raw_crypto_data.columns if 'Close' in col]
    crypto_selected_columns = ['Date'] + crypto_close_columns
    data_for_hw = imputed_raw_crypto_data[crypto_selected_columns].copy()

    # 2. Clean column names
    data_for_hw.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)

    # Select specific cryptocurrencies
    selected_cryptos = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    available_cols = [col for col in selected_cryptos if col in data_for_hw.columns]
    data_for_hw = data_for_hw[['Date'] + available_cols]

    # 4. Set 'Date' as index
    data_for_hw['Date'] = pd.to_datetime(data_for_hw['Date'])
    data_for_hw.set_index('Date', inplace=True)

    # Variable selection
    chosen_variable = st.selectbox("Select Cryptocurrency for analysis, model training, and testing:", available_cols)

    series = data_for_hw[chosen_variable].dropna()

    # Seasonal period input
    st.header("Seasonality Settings")
    seasonal_option = st.checkbox("Specify seasonal period (e.g., for daily enter 7,weekly enter 52, for monthly enter 12):", value=False)

    if seasonal_option:
        seasonal_period = st.number_input("Enter seasonal period:", min_value=2, max_value=1000, value=12, step=1)
    else:
        seasonal_period = None

    # Split into training and test sets
    train_ratio = 0.8
    split_index = int(len(series) * train_ratio)
    train_series = series.iloc[:split_index]
    test_series = series.iloc[split_index:]

    if st.button("CLICK BUTTON TO FIT HOLT WINTER MODEL"):
        try:
            with st.spinner("Fitting model..."):
                trend_type = 'add'  # default trend
                seasonal_type = 'add' if seasonal_period else None
                model_kwargs = {
                    'trend': trend_type,
                    'seasonal': seasonal_type,
                    'initialization_method': 'estimated'
                }
                if seasonal_period:
                    model_kwargs['seasonal_periods'] = seasonal_period

                model = ExponentialSmoothing(
                    train_series,
                    **model_kwargs
                )
                hw_fit = model.fit()

            # Fitted values
            fitted_values = hw_fit.fittedvalues

            # Show model summary
            st.subheader("Model Summary")
            st.text(hw_fit.summary())

            # Forecast test data
            forecast_steps = len(test_series)
            forecast = hw_fit.forecast(steps=forecast_steps)

            # Error metrics
            actuals = test_series
            forecast_series = forecast

            mse = mean_squared_error(actuals, forecast_series)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(actuals, forecast_series)

            # Display metrics
            st.markdown(" ")
            st.markdown("---")
            st.write("### Model Evaluation on Test Data")
            st.write(f"**Mean Absolute Error (MAE):** {mae:.2f}")
            st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")
            st.write(f"**Root Mean Squared Error (RMSE):** {rmse:.2f}")

            # Plot in-sample fit
            fig1, ax1 = plt.subplots(figsize=(10, 6))
            ax1.plot(train_series.index, train_series, label='Actual Training Data')
            ax1.plot(fitted_values.index, fitted_values, label='Fitted Values', linestyle='--')
            ax1.set_title('Training Data vs Fitted Values (Holt-Winters)')
            ax1.set_xlabel('Date')
            ax1.set_ylabel(chosen_variable)
            ax1.legend()
            st.pyplot(fig1)

            # Plot Actual vs Forecasted
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            ax2.plot(test_series.index, test_series, label='Actual', marker='o')
            ax2.plot(forecast.index, forecast, label='Forecasted', marker='x')
            ax2.set_title('Actual vs Forecasted on Test Data')
            ax2.set_xlabel('Date')
            ax2.set_ylabel(chosen_variable)
            ax2.legend()
            st.pyplot(fig2)

        except Exception as e:
            st.error(f"An error occurred during model fitting or forecasting: {e}")

holt_winter()