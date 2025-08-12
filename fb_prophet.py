import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error,mean_squared_error
from prophet import Prophet
from Data_Understanding import imputed_raw_crypto_data

def run_prophet_forecast():
    st.markdown("            ") 
    st.markdown("            ") 
    st.title("Cryptocurrency Price Forecast with Prophet")

    # Extract relevant columns
    crypto_close_columns = [col for col in imputed_raw_crypto_data.columns if 'Close' in col]
    crypto_selected_columns = ['Date'] + crypto_close_columns
    data_for_fb_prophet = imputed_raw_crypto_data[crypto_selected_columns].copy()
    data_for_fb_prophet.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)
    data_for_fb_prophet = data_for_fb_prophet[['Date', 'PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']]

    # Rename columns to remove ' Close'
    #data_for_fb_prophet.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)

    # Available variables to analyze
    available_vars = [col for col in data_for_fb_prophet.columns if col != 'Date']
    if not available_vars:
        st.error("No valid 'Close' columns found in the data.")
        st.stop()

    # User selects variable
    chosen_variable = st.selectbox("Select Cryptocurrency for use in analysis, model training and test:", available_vars)

    if chosen_variable:
        # Prepare the series
        series = data_for_fb_prophet[['Date', chosen_variable]].dropna().reset_index(drop=True)
        if series.empty:
            st.error("The selected variable has no data after removing NaNs. Please choose another variable.")
        else:
            series.columns = ['ds', 'y']
            series['ds'] = pd.to_datetime(series['ds'])

            # Split data into train/test
            train_ratio = 0.7
            split_idx = int(len(series) * train_ratio)

            # Check if split is valid
            if split_idx == 0 or split_idx >= len(series):
                st.error("Not enough data to split into train and test sets. Please select a variable with more data.")
            else:
                train_series = series.iloc[:split_idx].copy()
                test_series = series.iloc[split_idx:].copy()

                # Fit Prophet model
                model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False, seasonality_mode='additive')
                try:
                    model.fit(train_series)
                except Exception as e:
                    st.error(f"Error fitting the model: {e}")
                    st.stop()

                # Create future dataframe for the test period
                future = model.make_future_dataframe(periods=len(test_series), freq='D')
                forecast = model.predict(future)

                forecast.set_index('ds', inplace=True)

                # Get forecasted values for test period
                forecast_test = forecast.loc[forecast.index.isin(test_series['ds'])]['yhat']
                actuals = test_series.set_index('ds')['y']

                # Check if forecast and actuals are non-empty
                if forecast_test.empty or actuals.empty:
                    st.error("Forecast or actuals data is empty. Cannot compute errors.")
                else:
                    # Align forecast and actuals
                    common_idx = forecast_test.index.intersection(actuals.index)
                    if len(common_idx) == 0:
                        st.error("No overlapping dates between forecast and actuals.")
                    else:
                        forecast_test_aligned = forecast_test.loc[common_idx]
                        actuals_aligned = actuals.loc[common_idx]

                        # Calculate errors
                        mae = mean_absolute_error(actuals_aligned, forecast_test_aligned)
                        mse = mean_squared_error(actuals_aligned, forecast_test_aligned)
                        rmse = np.sqrt(mse)

                        st.markdown(" ")
                        st.markdown("---")  
                        st.write("### Model Evaluation on test data set")
                        st.write(f"**Mean Absolute Error(MAE):** {mae:.2f}")
                        st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")
                        st.write(f"**Root Mean Squared Error (RMSE):** {rmse:.2f}")

                        # Plot actual vs forecast
                        fig, ax = plt.subplots(figsize=(12, 6))
                        ax.plot(actuals.index, actuals, label='Actual')
                        ax.plot(forecast_test.index, forecast_test, label='Forecast', color='red')
                        ax.legend()
                        ax.set_title('Actual vs Prophet Forecast on Test Set')
                        st.pyplot(fig)

#run_prophet_forecast()