import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import mean_absolute_error,mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential # pyright: ignore[reportMissingImports]
from tensorflow.keras.layers import LSTM, Dense  # pyright: ignore[reportMissingImports]
from Data_Understanding import imputed_raw_crypto_data
from keras.models import Model
from keras.layers import Input, LSTM, Dense


def lstm_no_scaled_manual_search():
    # Set seed
    np.random.seed(42)
    tf.random.set_seed(42)
    st.markdown("            ")
    st.markdown("            ")
    st.title("Crypto Time Series Forecasting with LSTM and STL Decomposition with Manual Hyperparameter Tuning")
    st.markdown("            ")

    # Data preparation
    df = pd.DataFrame(imputed_raw_crypto_data)
    df['Date'] = pd.to_datetime(df['Date'])
    crypto_close_columns = [col for col in df.columns if 'Close' in col]
    crypto_selected_columns = ['Date'] + crypto_close_columns
    data_for_lstm = df[crypto_selected_columns].copy()
    data_for_lstm.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)

    selected_cryptos = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    available_cryptos = [col for col in selected_cryptos if col in data_for_lstm.columns]
    data_for_lstm = data_for_lstm[['Date'] + available_cryptos]
    data_for_lstm.set_index('Date', inplace=True)

    # User select variable
    chosen_variable = st.selectbox("Select Cryptocurrency for modeling:", data_for_lstm.columns.tolist())

    if chosen_variable:
        series = data_for_lstm[chosen_variable].dropna()

        # STL decomposition
        period = 7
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

        residual = res.resid

        # Define hyperparameter ranges
        n_steps_options = [7, 14]        # Sequence lengths
        units_options = [50, 100, 150]   # LSTM units
        epochs_options = [50, 100]
        batch_size_options = [16, 32]

        results = []

        # Hyperparameter Search with spinner
        with st.spinner("Searching for the best hyperparameters..."):
            for n_steps in n_steps_options:
                for units in units_options:
                    for epochs in epochs_options:
                        for batch_size in batch_size_options:
                            try:
                                # Create sequences
                                def create_sequences(data, n_steps):
                                    X, y = [], []
                                    for i in range(len(data) - n_steps):
                                        X.append(data[i:i + n_steps])
                                        y.append(data[i + n_steps])
                                    return np.array(X), np.array(y)

                                X, y = create_sequences(residual.values, n_steps)

                                # Split train/test
                                split_idx = int(len(X) * 0.8)
                                X_train, X_test = X[:split_idx], X[split_idx:]
                                y_train, y_test = y[:split_idx], y[split_idx:]

                                # Reshape for LSTM
                                X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
                                X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

                                # Build model


                                inputs = Input(shape=(n_steps, 1))
                                x = LSTM(units, activation='relu')(inputs)
                                output = Dense(1)(x)
                                model = Model(inputs=inputs, outputs=output)
                                model.compile(optimizer='adam', loss='mse')

                                # Train model
                                model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

                                # Forecast residuals
                                y_pred = model.predict(X_test).flatten()

                                # Reconstruct forecasted series with fix
                                residual_idx_start = split_idx + n_steps

                                # Safely get matching length trend and seasonal components
                                trend_slice = res.trend.iloc[residual_idx_start: residual_idx_start + len(y_pred)]
                                seasonal_slice = res.seasonal.iloc[residual_idx_start: residual_idx_start + len(y_pred)]
                                min_length = min(len(trend_slice), len(seasonal_slice), len(y_pred))
                                # Safely get matching length trend and seasonal components
                                trend_slice = res.trend.iloc[residual_idx_start: residual_idx_start + len(y_pred)]
                                seasonal_slice = res.seasonal.iloc[residual_idx_start: residual_idx_start + len(y_pred)]

                                min_length = min(len(trend_slice), len(seasonal_slice), len(y_pred))
                                trend_seasonal_future = (trend_slice.iloc[:min_length].values + seasonal_slice.iloc[:min_length].values)

                                # Plot residuals forecasted + trend/seasonal
                                forecast_series = y_pred[:min_length] + trend_seasonal_future

                                # Actual observed values
                                actuals = series.iloc[residual_idx_start : residual_idx_start + min_length]

                                # Calculate performance metrics
                                mae = mean_absolute_error(actuals, forecast_series)
                                mse = mean_squared_error(actuals, forecast_series)
                                rmse = np.sqrt(mse)

                                # Store results
                                results.append({
                                    'n_steps': n_steps,
                                    'units': units,
                                    'epochs': epochs,
                                    'batch_size': batch_size,
                                    'MAE': mae,
                                    'RMSE': rmse
                                })
                            except Exception:
                                continue
            # End of hyperparameter search
        # Find best configuration
        results_df = pd.DataFrame(results)
        if not results_df.empty:
            best = results_df.loc[results_df['MAE'].idxmin()]

            st.write("### Best Hyperparameters based on MAE:")
            st.write(best)

            # Retrain final model with best hyperparameters
            with st.spinner("Training final model with best hyperparameters..."):
                n_steps_best = int(best['n_steps'])
                units_best = int(best['units'])
                epochs_best = int(best['epochs'])
                batch_size_best = int(best['batch_size'])

                # Create final sequences
                def create_sequences_final(data, n_steps):
                    X, y = [], []
                    for i in range(len(data) - n_steps):
                        X.append(data[i:i + n_steps])
                        y.append(data[i + n_steps])
                    return np.array(X), np.array(y)

                X, y = create_sequences_final(residual.values, n_steps_best)

                # Split into train/test
                split_idx = int(len(X) * 0.8)
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]

                # Reshape for LSTM
                X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
                X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

                # Build and train final model


                inputs = Input(shape=(n_steps_best, 1))
                x = LSTM(units_best, activation='relu')(inputs)
                output = Dense(1)(x)
                final_model = Model(inputs=inputs, outputs=output)
                final_model.compile(optimizer='adam', loss='mse')
                final_model.fit(X_train, y_train, epochs=epochs_best, batch_size=batch_size_best, verbose=0)

                # Generate forecast
                y_pred = final_model.predict(X_test).flatten()

                # Get trend and seasonal for forecast period
                residual_idx_start = split_idx + n_steps_best
                trend_slice = res.trend.iloc[residual_idx_start: residual_idx_start + len(y_pred)]
                seasonal_slice = res.seasonal.iloc[residual_idx_start: residual_idx_start + len(y_pred)]
                min_length = min(len(trend_slice), len(seasonal_slice), len(y_pred))
                trend_seasonal_future = (trend_slice.iloc[:min_length].values + seasonal_slice.iloc[:min_length].values)

                # Final forecast
                forecast_series = y_pred[:min_length] + trend_seasonal_future

                # Actuals
                actuals = series.iloc[residual_idx_start : residual_idx_start + min_length]

                # Compute metrics
                mae = mean_absolute_error(actuals, forecast_series)
                mse = mean_squared_error(actuals, forecast_series)
                rmse = np.sqrt(mse)

                # Plot final forecast
                plt.figure(figsize=(12, 6))
                plt.plot(actuals.index, actuals, label='Actual')
                plt.plot(actuals.index, forecast_series, label='Forecast', color='red')
                plt.title('Final Forecast with Best Hyperparameters')
                plt.legend()
                plt.show()

                # Show accuracy
                st.markdown("### Final Model Performance")
                st.write(f"MAE: {mae:.2f}")
                st.write(f"RMSE: {rmse:.2f}")

        else:
            st.write("No successful hyperparameter configurations found.")

lstm_no_scaled_manual_search()
### best combination
# n_step=7
# units = 100
# epoch = 50
# batch size =32