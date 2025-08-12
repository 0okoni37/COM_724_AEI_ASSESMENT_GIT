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

# Arima model with data transformation 


def crypto_arima_analysis_with_data_transformation():
    # Extract relevant columns
    crypto_close_columns = [col for col in imputed_raw_crypto_data.columns if 'Close' in col]
    crypto_selected_columns = ['Date'] + crypto_close_columns
    data_for_arima = imputed_raw_crypto_data[crypto_selected_columns].copy()
    data_for_arima.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)
    # Selecting specific cryptocurrencies
    data_for_arima = data_for_arima[['Date', 'PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']]
    # Set Date as index
    data_for_arima.set_index('Date', inplace=True)

# Streamlit interface
    st.markdown("            ") 
    st.markdown("            ") 
    st.title("Forcasting cryptocurrency price using ARIMA(Auto Arima) Model, With Data Transformation")

    st.markdown("            ")
    # Select a cryptocurrency for analysis
    variable = st.selectbox("Select Cryptocurrency for use in analysis, model training and test:", data_for_arima.columns.tolist())

    series = data_for_arima[variable].dropna()

    st.write(f"Analyzing: **{variable}**")

    # 1. Check stationarity with ADF test
    st.subheader("Stationarity Check (ADF Test)")
    adf_result = adfuller(series)
    st.write(f"ADF Statistic: {adf_result[0]:.4f}")
    st.write(f"p-value: {adf_result[1]:.4f}")

    # 2. Transformation if not stationary
    if adf_result[1] > 0.05:
        #st.write("Series is non-stationary. Applying log transform and differencing...")
        st.info("From stationarity Check result above, Series is non-stationary. Applying log transform and differencing....")
        try:
            # Handle zero or negative values
            min_value = series.min()
            if min_value <= 0:
                series_log = np.log(series + 1 - min_value)
            else:
                series_log = np.log(series)
        except:
            series_log = np.log(series + 1 - min_value)
        series_diff = series_log.diff().dropna()
        adf_result2 = adfuller(series_diff)
        st.write(f"Post-transformation ADF Statistic: {adf_result2[0]:.4f}")
        st.write(f"p-value: {adf_result2[1]:.4f}")
        if adf_result2[1] > 0.05:
            st.info("Still non-stationary after transformation. Proceeding with differenced series.")
            series_processed = series_diff
            fixed_d = 1
        else:
            st.markdown("**Series is now stationary.**")
            series_processed = series_diff
            fixed_d = 1
    else:
        st.info("Series is stationary.")
        series_processed = series
        fixed_d = 0

    # 3. Split into train and test
    split_idx = int(len(series_processed) * 0.8)
    train_series = series_processed.iloc[:split_idx]
    test_series = series_processed.iloc[split_idx:]

    # 4. Fit auto_arima model
    st.markdown("------") 
    st.subheader("Arima Model")
    with st.spinner('Model is running...'):
        model = pm.auto_arima(
            train_series,
            seasonal=True,
            m=7,
            max_p=3,
            max_q=3,
            max_P=1,
            max_Q=1,
            d=fixed_d,
            D=1,
            stepwise=True,
            trace=False,
            error_action='ignore',
            suppress_warnings=True
            )
    st.success('Model training completed!')
    st.write("Best model summary:")
    st.write(model.summary())

    # 5. Residual diagnostics
    residuals = pd.Series(model.resid())

    st.subheader("Residuals")
    fig_resid, ax_resid = plt.subplots()
    residuals.plot(title='Residuals', ax=ax_resid)
    st.pyplot(fig_resid)

    st.subheader("Residuals ACF")
    fig_acf, ax_acf = plt.subplots()
    plot_acf(residuals, lags=40, ax=ax_acf)
    ax_acf.set_title('Residuals ACF')
    st.pyplot(fig_acf)

    st.subheader("Ljung-Box Test")
    lb_test = acorr_ljungbox(residuals, lags=[12], return_df=True)
    st.write(lb_test)

    # 6. Forecast
    n_periods = len(test_series)
    forecast, conf_int = model.predict(n_periods=n_periods, return_conf_int=True)
    
    # Calculate error metrics
    mae = mean_absolute_error(test_series, forecast)
    mse = mean_squared_error(test_series, forecast)
    rmse = np.sqrt(mse)


    st.markdown(" ")
    st.markdown("---")  
    st.write("### Model Evaluation on test data set")
    st.write(f"**Mean Absolute Error(MAE):** {mae:.2f}")
    st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")
    st.write(f"**Root Mean Squared Error (RMSE):** {rmse:.2f}")


    # 7. Plot forecast vs actual
    st.subheader("Forecast vs Actual")
    fig_forecast, ax = plt.subplots()
    ax.plot(test_series.index, test_series.values, label='Actual')
    ax.plot(test_series.index, forecast, label='Forecast', color='red')
    ax.fill_between(test_series.index, conf_int[:, 0], conf_int[:, 1], color='pink', alpha=0.3)
    ax.legend()
    ax.set_title('Forecast vs Actual')
    st.pyplot(fig_forecast)

#crypto_arima_analysis_with_data_transformation()

