import streamlit as st
import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from Data_Understanding import imputed_raw_crypto_data

def svr_model_with_scaling():
    st.markdown("            ") 
    st.markdown("            ") 
    st.title("Cryptocurrency Time Series Forecasting with SVR, Without Data Scaling")
    
    # Extract relevant columns
    crypto_close_columns = [col for col in imputed_raw_crypto_data.columns if 'Close' in col]
    crypto_selected_columns = ['Date'] + crypto_close_columns
    data_for_svr = imputed_raw_crypto_data[crypto_selected_columns].copy()
    
    # Clean column names
    data_for_svr.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)
    
    # Select specific cryptocurrencies
    selected_cryptos = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    data_for_svr = data_for_svr[['Date'] + selected_cryptos]
    
    # Set 'Date' as index
    data_for_svr.set_index('Date', inplace=True)
    
    # Show available variables
    #st.subheader("Available Variables")
    #st.write(list(data_for_svr.columns))
    
    st.markdown("            ")
    # User selects variable
    chosen_variable = st.selectbox("Select Cryptocurrency for use in analysis, model training and test:", list(data_for_svr.columns))
    
    if chosen_variable:
        with st.spinner("Processing data, scaling, training model, and making predictions..."):
            series = data_for_svr[chosen_variable].dropna()
    
            # Create lagged features
            n_lag = 5
            X, Y = [], []
    
            for i in range(n_lag, len(series)):
                X.append(series.values[i - n_lag:i])
                Y.append(series.values[i])
    
            X = np.array(X)
            Y = np.array(Y)
    
            # Scale features and target
            scaler_X = StandardScaler()
            scaler_Y = StandardScaler()
            X_scaled = scaler_X.fit_transform(X)
            Y_scaled = scaler_Y.fit_transform(Y.reshape(-1, 1)).ravel()
    
            # Split into training and testing sets
            split_index = int(0.7 * len(X_scaled))
            X_train, X_test = X_scaled[:split_index], X_scaled[split_index:]
            Y_train, Y_test = Y_scaled[:split_index], Y_scaled[split_index:]
    
            # Train SVR with scaled data
            svr = SVR(kernel='linear', C=100, epsilon=0.01, gamma='scale')
            svr.fit(X_train, Y_train)
    
            # Make predictions on test data
            Y_pred_scaled = svr.predict(X_test)
    
            # Inverse transform predictions
            Y_pred = scaler_Y.inverse_transform(Y_pred_scaled.reshape(-1, 1)).ravel()
            Y_test_actual = scaler_Y.inverse_transform(Y_test.reshape(-1,1)).ravel()
    
            # Evaluate performance
            mae = mean_absolute_error(Y_test_actual, Y_pred)
            mse = mean_squared_error(Y_test, Y_pred)
            rmse = np.sqrt(mse)
    
            # Show results
            st.markdown(" ")
            st.markdown("---")  
            st.write("### Model Evaluation on test data set")
            st.write(f"**Mean Absolute Error(MAE):** {mae:.2f}")
            st.write(f"**Mean Squared Error (MSE):** {mse:.2f}")
            st.write(f"**Root Mean Squared Error (RMSE):** {rmse:.2f}")
    
            # Plot actual vs predicted
            fig, ax = plt.subplots(figsize=(10, 6))
            dates = series.index[split_index + n_lag:]
            ax.plot(dates, Y_test_actual, label='Actual')
            ax.plot(dates, Y_pred, label='Predicted')
            ax.set_xlabel('Date')
            ax.set_ylabel(chosen_variable)
            ax.set_title(f'{chosen_variable} - Actual vs Predicted')
            ax.legend()
            st.pyplot(fig)
#svr_model_with_scaling()