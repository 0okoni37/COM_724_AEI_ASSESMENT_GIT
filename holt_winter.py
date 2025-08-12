import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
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

    # --- Model tuning options ---
    st.header("Model Tuning Options")
    trend_option = st.selectbox("Trend component:", ["none", "add", "mul"])
    damped_trend = st.checkbox("Damped trend?", value=False)
    optimize_params = st.checkbox("Optimize smoothing parameters?", value=True)

    # Smoothing params if not optimizing
    if not optimize_params:
        smoothing_level = st.slider("Level smoothing parameter (0 to 1):", 0.0, 1.0, 0.2)
        smoothing_trend = st.slider("Trend smoothing parameter (0 to 1):", 0.0, 1.0, 0.2)
        smoothing_seasonal = st.slider("Seasonal smoothing parameter (0 to 1):", 0.0, 1.0, 0.2)
    else:
        smoothing_level = None
        smoothing_trend = None
        smoothing_seasonal = None

    # Seasonality settings
    st.header("Seasonality Settings")
    seasonal_option = st.checkbox("Specify seasonal period (e.g.7 for daily data,53 for weekly, 12 for monthly data):", value=False)

    if seasonal_option:
        seasonal_period = st.number_input("Enter seasonal period:", min_value=2, max_value=1000, value=12, step=1)
        seasonality_type = st.radio("Select seasonality type:", ("Additive", "Multiplicative"))
        seasonal_mode = 'add' if seasonality_type == 'Additive' else 'mul'
    else:
        seasonal_period = None
        seasonal_mode = None

    # Split into train/test
    train_ratio = 0.8
    split_idx = int(len(series) * train_ratio)
    train_series = series.iloc[:split_idx]
    test_series = series.iloc[split_idx:]

    if st.button("CLICK BUTTON TO FIT HOLT WINTER MODEL"):
        try:
            with st.spinner("Fitting model..."):
                # Build model parameters dict
                model_kwargs = {
                    'trend': trend_option if trend_option != 'none' else None,
                    'seasonal': seasonal_mode,
                    'initialization_method': 'estimated'
                }
                if seasonal_period:
                    model_kwargs['seasonal_periods'] = seasonal_period

                # Instantiate the model
                hw_model = ExponentialSmoothing(
                    train_series,
                    **{k: v for k, v in model_kwargs.items() if v is not None}
                )

                # Fit the model with or without optimization
                if not optimize_params:
                    hw_fit = hw_model.fit(
                        smoothing_level=smoothing_level,
                        smoothing_trend=smoothing_trend,
                        smoothing_seasonal=smoothing_seasonal,
                        optimized=False
                    )
                else:
                    hw_fit = hw_model.fit(optimized=True)

            # Generate fitted values
            fitted_values = hw_fit.fittedvalues

            # Show model summary
            st.subheader("Model Summary")
            st.text(hw_fit.summary())

            # Forecast test data
            steps = len(test_series)
            forecast = hw_fit.forecast(steps=steps)

            # Calculate errors
            actuals = test_series
            forecast_series = forecast

            mse = mean_squared_error(actuals, forecast_series)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(actuals, forecast_series)

            # Display evaluation metrics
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

