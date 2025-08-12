import streamlit as st
import pandas as pd
import numpy as np
import pmdarima as pm
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error
from Data_Understanding import imputed_raw_crypto_data
import warnings
warnings.simplefilter("ignore", FutureWarning)

# Arima Model without data transformation

def run_crypto_arima_analysis():
    # Prepare Data
    crypto_close_columns = [col for col in imputed_raw_crypto_data.columns if 'Close' in col]
    crypto_selected_columns = ['Date'] + crypto_close_columns
    data_for_arima = imputed_raw_crypto_data[crypto_selected_columns].copy()
    data_for_arima.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)
    data_for_arima = data_for_arima[['Date', 'PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']]

    # Set Date as index
    data_for_arima.set_index('Date', inplace=True)

    # Streamlit interface
    st.markdown("            ") 
    st.markdown("            ") 
    st.title("Forcasting cryptocurrency price using ARIMA(Auto Arima) Model, No Data Transformation")
    
    st.markdown("            ")
    # Variable selection
    variable = st.selectbox("Select Cryptocurrency for use in analysis, model training and test:", data_for_arima.columns.tolist())

    series_for_arima = data_for_arima[variable].dropna()

    st.write(f"Cryptocurrency Selected: **{variable}**")

    # 1. Stationarity Check
    st.write("### Stationarity Check (ADF Test)")
    adf_result = adfuller(series_for_arima)
    st.write(f"ADF Statistic: {adf_result[0]:.4f}")
    st.write(f"p-value: {adf_result[1]:.4f}")
    if adf_result[1] > 0.05:
        st.info("From stationarity Check result above, Series is non-stationary. You can choose differencing order (d) using below slider.")
        st.markdown("**Note:**")
        st.write(f"Increasing the differencing order (d) might or might not improve the result ")
        d_value = st.slider("Differencing order (d):", min_value=0, max_value=2, value=0)
    else:
        st.success("Series is stationary.")
        d_value = 0

    # 2. Split into train/test
    split_idx = int(len(series_for_arima) * 0.8)
    train_series_for_arima = series_for_arima.iloc[:split_idx]
    test_series_for_arima = series_for_arima.iloc[split_idx:]

    # 3. Fit auto_arima model
    if st.button("CLICK BUTTON TO FIT ARIMA MODEL"):
        with st.spinner("Fitting model..."):
            auto_model = pm.auto_arima(
                train_series_for_arima,
                seasonal=True,
                m=7,
                max_p=3,
                max_q=3,
                max_P=1,
                max_Q=1,
                d=d_value,
                D=1,
                stepwise=True,
                trace=False,
                error_action='ignore',
                suppress_warnings=True
            )
        st.success("Model fitted successfully!")
        st.write(auto_model.summary())

        # 4. Residual Diagnostics
        residuals = pd.Series(auto_model.resid())
        st.write("### Residuals Plot")
        fig1, ax1 = plt.subplots()
        residuals.plot(title='Residuals', ax=ax1)
        st.pyplot(fig1)

        st.write("### Residuals Autocorrelation")
        fig2, ax2 = plt.subplots()
        plot_acf(residuals, lags=40, ax=ax2)
        st.pyplot(fig2)

        # Ljung-Box test
        lb_result = acorr_ljungbox(residuals, lags=[12], return_df=True)
        st.write("### Ljung-Box test result")
        st.write(lb_result)

        # 5. Forecasting
        n_periods = len(test_series_for_arima)
        forecast, conf_int = auto_model.predict(n_periods=n_periods, return_conf_int=True)

        # Errors
        mae = mean_absolute_error(test_series_for_arima, forecast)
        mse = mean_squared_error(test_series_for_arima, forecast)
        rmse = np.sqrt(mse)



        st.markdown(" ")
        st.markdown("---")  
        st.write("### Model Evaluation on test data set")

        st.write(f"**Mean Absolute Error(MAE):** {mae:.2f}")
        st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")
        st.write(f"**Root Mean Squared Error (RMSE):** {rmse:.2f}")

        # Plot forecast vs actual
        fig3, ax3 = plt.subplots(figsize=(10, 5))
        ax3.plot(test_series_for_arima.index, test_series_for_arima.values, label='Actual')
        ax3.plot(test_series_for_arima.index, forecast, label='Forecast', color='red')
        ax3.fill_between(test_series_for_arima.index, conf_int[:, 0], conf_int[:, 1], color='pink', alpha=0.3)
        ax3.legend()
        ax3.set_title('Forecast vs Actual')
        st.pyplot(fig3)

#run_crypto_arima_analysis()

