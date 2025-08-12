import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import mean_absolute_error,mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential # pyright: ignore[reportMissingImports]
from tensorflow.keras.layers import LSTM, Dense # pyright: ignore[reportMissingImports]
from Data_Understanding import imputed_raw_crypto_data
from keras.models import Model
from keras.layers import Input, LSTM, Dense
import warnings
warnings.simplefilter("ignore", FutureWarning)

def lstm_scaled():
    # Set seed
    np.random.seed(42)
    tf.random.set_seed(42)
    st.markdown("            ") 
    st.markdown("            ") 
    st.title("Crypto Time Series Forecasting with LSTM and STL Decomposition with Scaling")
    st.markdown("            ") 

    # Convert imported data to DataFrame
    df = pd.DataFrame(imputed_raw_crypto_data)

    # Ensure 'Date' column is datetime
    df['Date'] = pd.to_datetime(df['Date'])

    # Extract relevant 'Close' columns
    crypto_close_columns = [col for col in df.columns if 'Close' in col]
    crypto_selected_columns = ['Date'] + crypto_close_columns
    data_for_lstm = df[crypto_selected_columns].copy()
    data_for_lstm.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)

    # Select specific cryptos if present
    selected_cryptos = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    available_cryptos = [col for col in selected_cryptos if col in data_for_lstm.columns]

    data_for_lstm = data_for_lstm[['Date'] + available_cryptos]
    data_for_lstm.set_index('Date', inplace=True)

    # User chooses variable
    chosen_variable = st.selectbox("Select Cryptocurrency to use in LSTM model training and test:", data_for_lstm.columns.tolist())

    if chosen_variable:
        series = data_for_lstm[chosen_variable].dropna()

        # STL decomposition
        period = 7  # weekly pattern
        stl = STL(series, period=period)
        res = stl.fit()

        # Plot decomposition
        fig, axs = plt.subplots(3, 1, figsize=(12, 8))
        axs[0].plot(series.index, series, label='Original Series')
        axs[0].set_title('Original Series')
        axs[1].plot(series.index, res.trend, label='Trend', color='orange')
        axs[1].set_title('Trend Component')
        axs[2].plot(series.index, res.seasonal, label='Seasonal', color='green')
        axs[2].set_title('Seasonal Component')
        plt.tight_layout()
        st.pyplot(fig)

        # Prepare data for LSTM
        residual = res.resid.values.reshape(-1, 1)

        # Scale residuals
        scaler = MinMaxScaler(feature_range=(0, 1))
        residual_scaled = scaler.fit_transform(residual)

        def create_sequences(data, n_steps):
            X, y = [], []
            for i in range(len(data) - n_steps):
                X.append(data[i:i + n_steps])
                y.append(data[i + n_steps])
            return np.array(X), np.array(y)

        n_steps = 14
        X, y = create_sequences(residual_scaled, n_steps)

        # Split into train and test
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Reshape for LSTM
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

        # Build and train LSTM
        #model = Sequential()
        #model.add(LSTM(100, activation='relu', input_shape=(n_steps, 1)))
        #model.add(Dense(1))
        #model.compile(optimizer='adam', loss='mse')
        inputs = Input(shape=(n_steps, 1))
        x = LSTM(100, activation='relu')(inputs)
        output = Dense(1)(x)
        model = Model(inputs=inputs, outputs=output)
        model.compile(optimizer='adam', loss='mse')

        # Train with spinner
        with st.spinner('Model is running...'):
            model.fit(X_train, y_train, epochs=100, batch_size=32, verbose=0)

        # Forecast residuals
        y_pred_scaled = model.predict(X_test).flatten()

        # Inverse transform to original residual scale
        y_pred_residuals = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

        # Reconstruct forecasted series
        residual_idx_start = split_idx + n_steps

        # Sum trend and seasonal components
        trend_seasonal = res.trend + res.seasonal
        
        # Get trend and seasonal components for forecast horizon
        trend_seasonal_future = trend_seasonal[residual_idx_start : residual_idx_start + len(y_pred_residuals)]
        
        # Final forecast by adding residual predictions (unscaled) to trend + seasonal
        forecast_series = y_pred_residuals + trend_seasonal_future.values
        
        # Actual observed values for comparison
        actuals = series.iloc[residual_idx_start : residual_idx_start + len(y_pred_residuals)]

        # Calculate error metrics
        mae = mean_absolute_error(actuals, forecast_series)
        mse = mean_squared_error(actuals, forecast_series)
        rmse = np.sqrt(mse)

        # Display error metrics
        st.markdown(" ")
        st.markdown("---")  
        st.write("### Model Evaluation on test data set")
        st.write(f"**Mean Absolute Error(MAE):** {mae:.2f}")
        st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")
        st.write(f"**Root Mean Squared Error (RMSE):** {rmse:.2f}")

        # Plot actual vs forecasted series
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.plot(actuals.index, actuals, label='Actual')
        ax2.plot(actuals.index, forecast_series, label='Forecast', color='red')
        ax2.set_title('LSTM Forecast vs Actual (Decomposition, Scaled Residuals)')
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)


#lstm_scaled()

