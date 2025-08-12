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
from skopt import gp_minimize
from skopt.space import Integer, Real
from skopt.utils import use_named_args
from Data_Understanding import imputed_raw_crypto_data



def lstm_bayesian_optimization():
    # Set seed
    np.random.seed(42)
    tf.random.set_seed(42)

    # Data setup
    df = pd.DataFrame(imputed_raw_crypto_data)
    df['Date'] = pd.to_datetime(df['Date'])

    crypto_cols = [col for col in df.columns if 'Close' in col]
    data_for_lstm = df[['Date'] + crypto_cols].copy()
    data_for_lstm.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)
    selected_cryptos = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    available_cryptos = [c for c in selected_cryptos if c in data_for_lstm.columns]
    data_for_lstm = data_for_lstm[['Date'] + available_cryptos]
    data_for_lstm.set_index('Date', inplace=True)

    chosen_variable = st.selectbox("Select Cryptocurrency for modeling:", data_for_lstm.columns.tolist())

    if not chosen_variable:
        return

    series = data_for_lstm[chosen_variable].dropna()

    # STL decomposition
    period = 7
    stl = STL(series, period=period)
    res = stl.fit()

    # Define search space for hyperparameters
    space = [
        Integer(7, 30, name='n_steps'),
        Integer(50, 150, name='units'),
        Integer(50, 200, name='epochs'),
        Integer(16, 64, name='batch_size')
    ]

    @use_named_args(space)
    def objective(n_steps, units, epochs, batch_size):
        try:
            # Create sequences
            def create_sequences(data, n_steps):
                X, y = [], []
                for i in range(len(data) - n_steps):
                    X.append(data[i:i + n_steps])
                    y.append(data[i + n_steps])
                return np.array(X), np.array(y)

            X, y = create_sequences(res.resid.values, int(n_steps))
            split_idx = int(0.8 * len(X))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            # Reshape for LSTM
            X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
            X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

            # Build model
            inputs = Input(shape=(int(n_steps), 1))
            x = LSTM(int(units), activation='relu')(inputs)
            output = Dense(1)(x)
            model = Model(inputs=inputs, outputs=output)
            model.compile(optimizer='adam', loss='mse')

            # Fit model
            model.fit(X_train, y_train, epochs=int(epochs), batch_size=int(batch_size), verbose=0)

            # Predict residuals
            y_pred = model.predict(X_test).flatten()

            # Determine the start index for trend/seasonal
            residual_idx_start = split_idx + int(n_steps)
            len_pred = len(y_pred)

            # Capture trend and seasonal components safely, matching length
            trend_slice = res.trend.iloc[residual_idx_start: residual_idx_start + len_pred]
            seasonal_slice = res.seasonal.iloc[residual_idx_start: residual_idx_start + len_pred]
            min_len = min(len(trend_slice), len(seasonal_slice), len_pred)

            trend_seasonal_future = (trend_slice.iloc[:min_len].values + seasonal_slice.iloc[:min_len].values)

            # Final forecast
            forecast_series = y_pred[:min_len] + trend_seasonal_future

            # Actual observed values
            actuals = series.iloc[residual_idx_start: residual_idx_start + min_len]

            # Compute MAE for evaluation
            mae = mean_absolute_error(actuals, forecast_series)
            return mae
        except:
            # In case of error, assign large value to be minimized
            return 1e6

    with st.spinner("Running Bayesian hyperparameter search..."):
        res = gp_minimize(
            func=objective,
            dimensions=space,
            n_calls=30,  # Number of evaluations, you can increase as needed
            random_state=42
        )

    # Extract best hyperparameters
    best_n_steps = res.x[0]
    best_units = res.x[1]
    best_epochs = res.x[2]
    best_batch_size = res.x[3]

    st.write("### Best Hyperparameters found:")
    st.write(f"n_steps: {best_n_steps}")
    st.write(f"units: {best_units}")
    st.write(f"epochs: {best_epochs}")
    st.write(f"batch_size: {best_batch_size}")

    # Retrain final model with best hyperparameters
    with st.spinner("Training final model with best hyperparameters..."):

        def create_sequences_final(data, n_steps):
            X, y = [], []
            for i in range(len(data) - n_steps):
                X.append(data[i:i + n_steps])
                y.append(data[i + n_steps])
            return np.array(X), np.array(y)

        X, y = create_sequences_final(res.resid.values, int(best_n_steps))
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))



        inputs = Input(shape=(int(best_n_steps), 1))
        x = LSTM(int(best_units), activation='relu')(inputs)
        output = Dense(1)(x)
        final_model = Model(inputs=inputs, outputs=output)
        final_model.compile(optimizer='adam', loss='mse')

        final_model.fit(X_train, y_train, epochs=int(best_epochs), batch_size=int(best_batch_size), verbose=0)

        # Generate forecast
        y_pred = final_model.predict(X_test).flatten()

        # Get trend and seasonal components for forecast period
        residual_idx_start = split_idx + int(best_n_steps)
        trend_slice = res.trend.iloc[residual_idx_start: residual_idx_start + len(y_pred)]
        seasonal_slice = res.seasonal.iloc[residual_idx_start: residual_idx_start + len(y_pred)]
        min_len = min(len(trend_slice), len(seasonal_slice), len(y_pred))
        trend_seasonal_future = (trend_slice.iloc[:min_len].values + seasonal_slice.iloc[:min_len].values)

        # Final forecast series
        forecast_series = y_pred[:min_len] + trend_seasonal_future

        # Actual data for comparison
        actuals = series.iloc[residual_idx_start: residual_idx_start + min_len]

        # Final evaluation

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

        # Plot forecast vs actual
        plt.figure(figsize=(12, 6))
        plt.plot(actuals.index, actuals, label='Actual')
        plt.plot(actuals.index, forecast_series, label='Forecast', color='red')
        plt.title('Forecast with Best Hyperparameters')
        plt.legend()
        plt.show()


lstm_bayesian_optimization()
