import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from tensorflow.keras.models import Model # pyright: ignore[reportMissingImports]
from tensorflow.keras.layers import Input, LSTM, Dense # pyright: ignore[reportMissingImports]
from keras.models import Model
from keras.layers import Input, LSTM, Dense
from Data_Understanding import imputed_raw_crypto_data


def buy_sell_signal():
    # Set seed for reproducibility
    np.random.seed(42)
    import tensorflow as tf
    tf.random.set_seed(42)

    # Title and descriptions
    st.title("Crypto Time Series Forecasting  and Trading Signal")
    st.markdown(" ")
    st.markdown(" ")
    
    # Load and prepare data
    raw_data = imputed_raw_crypto_data  # imported data
    df = pd.DataFrame(raw_data)
    df['Date'] = pd.to_datetime(df['Date'])

    # Filter for 'Close' columns, rename
    crypto_close_columns = [col for col in df.columns if 'Close' in col]
    data_for_lstm = df[['Date'] + crypto_close_columns].copy()
    data_for_lstm.rename(lambda x: x.replace(' Close', ''), axis=1, inplace=True)

    # Choose cryptos of interest if available
    selected_cryptos = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    available_cryptos = [col for col in selected_cryptos if col in data_for_lstm.columns]
    data_for_lstm = data_for_lstm[['Date'] + available_cryptos]
    data_for_lstm.set_index('Date', inplace=True)

    # User selects crypto
    st.markdown(" ")
    chosen_variable = st.selectbox("Select Cryptocurrency for Forecasting:", data_for_lstm.columns.tolist())

    if chosen_variable:
        series = data_for_lstm[chosen_variable].dropna()

        # STL decomposition
        period = 7
        stl = STL(series, period=period)
        res = stl.fit()

        residual = res.resid

        # Sequence creation function
        def create_sequences(data, n_steps):
            X, y = [], []
            for i in range(len(data) - n_steps):
                X.append(data[i:i + n_steps])
                y.append(data[i + n_steps])
            return np.array(X), np.array(y)

        n_steps = 14  # fixed sequence length
        X, y = create_sequences(residual.values, n_steps)

        # Reshape for LSTM
        X = X.reshape((X.shape[0], n_steps, 1))

        # Build the model
        input_layer = Input(shape=(n_steps, 1))
        x = LSTM(100, activation='relu')(input_layer)
        output_layer = Dense(1)(x)
        model = Model(inputs=input_layer, outputs=output_layer)
        model.compile(optimizer='adam', loss='mse')

        # Train the model
        model.fit(X, y, epochs=100, batch_size=32, verbose=0)

        # Prepare full residuals for prediction
        def prepare_input(series, n_steps):
            seqs = []
            for i in range(len(series) - n_steps):
                seqs.append(series[i:i + n_steps])
            return np.array(seqs)

        all_residuals = residual.values
        X_full = prepare_input(all_residuals, n_steps)
        X_full = X_full.reshape((X_full.shape[0], n_steps, 1))
        residual_preds = model.predict(X_full).flatten()

        # Create residual Series aligned with original series
        residual_series = pd.Series(residual_preds, index=series.index[n_steps:])

        # Align trend and seasonal components
        trend_aligned = res.trend.loc[residual_series.index]
        seasonal_aligned = res.seasonal.loc[residual_series.index]
        trend_seasonal = trend_aligned + seasonal_aligned

        # Forecast next 60 days
        future_days = 60
        last_resid_seq = residual_series.values[-n_steps:]
        forecast_residuals = []

        for _ in range(future_days):
            pred_input = last_resid_seq.reshape(1, n_steps, 1)
            pred = model.predict(pred_input)[0][0]
            forecast_residuals.append(pred)
            last_resid_seq = np.append(last_resid_seq[1:], pred)

        # Use last trend and seasonal components for forecast
        trend_future = trend_aligned.iloc[-future_days:].values
        seasonal_future = seasonal_aligned.iloc[-future_days:].values
        forecast_values = np.array(forecast_residuals) + trend_future + seasonal_future

        # Create a Series for forecasted values
        future_dates = pd.date_range(start=series.index[-1] + pd.Timedelta(days=1), periods=future_days)
        future_forecast = pd.Series(forecast_values, index=future_dates)

        # Concatenate historical and forecasted data
        train_df = pd.DataFrame({
            'Date': series.index,
            f'{chosen_variable}': series.values
        }).set_index('Date')

        forecast_df = pd.DataFrame({
            'Date': future_dates,
            f'{chosen_variable}': forecast_values
        }).set_index('Date')

        full_df = pd.concat([train_df, forecast_df])

        # Save full data to CSV in memory
        csv_data_for_download = full_df.to_csv().encode('utf-8')

        # Plot historical data and forecast
        st.markdown("------")
        st.markdown(" ")
        plt.figure(figsize=(14, 6))
        plt.plot(series.index, series.values, label='Historical')
        plt.plot(future_dates, forecast_values, label='Forecast', marker='o')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.title(f'{chosen_variable}: Next {future_days} Days Forecast')
        plt.legend()
        st.pyplot(plt)

        # Download button for full data
        st.download_button(
            label=f"Download {chosen_variable} Full Data (Historical + Forecast)",
            data=csv_data_for_download,
            file_name=f"{chosen_variable}_full_data.csv",
            mime="text/csv"
        )

        # Display selected date price
        st.markdown(" ")
        st.markdown("----------------------")
        st.markdown("### Trading Signal Section")
        st.markdown("----------------------")
        st.markdown(" ")
        st.markdown("**Select Date to see the corresponding price for your choosen cyrptocurrency**")
        full_df_dates = full_df.index.date
        selected_date_full = st.date_input(
            "Select a date to view the price (including forecast):",
            value=full_df.index[-1]
        )
        selected_date = pd.to_datetime(selected_date_full).date()
        if selected_date in full_df_dates:
            match_idx = list(full_df.index.date).index(selected_date)
            actual_dt = full_df.index[match_idx]
            price_full = full_df.loc[actual_dt, f'{chosen_variable}']
            st.write(f"Price of {chosen_variable} on {actual_dt.date()}: ${price_full:.2f}")
        else:
            st.write(f"No data available for {selected_date_full}.")

        # *******************************************************
        # --- New Section: Simulate Investment Amount on a Specific Date ---
        st.markdown(" ")
        st.markdown("----------------------")
        st.markdown("**Investment Calculation Based on Amount Invested**")
        st.markdown("***Enable user to see their profit, Loss and ROI Based on the amount invested,Date of buy and sell***")
        investment_amount = st.number_input("Enter your investment amount:", min_value=1, step=1, value=10000)

        # Input for buy and sell dates for investment
        min_date = full_df.index.min().date()
        max_date = full_df.index.max().date()

        investment_buy_date = st.date_input(
            "Select your buy date (for your invested amount):",
            value=min_date,
            min_value=min_date,
            max_value=max_date,
            key='investment_buy_date'
        )

        investment_sell_date = st.date_input(
            "Select your sell date (to see value of your holding):",
            value=max_date,
            min_value=min_date,
            max_value=max_date,
            key='investment_sell_date'
        )

        # Calculate and display the outcome
        if st.button("Calculate Investment Outcome"):
            buy_dt = pd.to_datetime(investment_buy_date)
            sell_dt = pd.to_datetime(investment_sell_date)
            full_df_index_dates = full_df.index.date

            if buy_dt.date() in full_df_index_dates and sell_dt.date() in full_df_index_dates:
                buy_idx = list(full_df.index.date).index(buy_dt.date())
                sell_idx = list(full_df.index.date).index(sell_dt.date())

                buy_price = full_df.iloc[buy_idx][f'{chosen_variable}']
                sell_price = full_df.iloc[sell_idx][f'{chosen_variable}']

                # Calculate how much crypto could be bought with $1000
                amount_bought = investment_amount / buy_price

                # Calculate total value at sell date
                total_value = amount_bought * sell_price

                # Display the results
                st.write(f"Buy {chosen_variable} at {buy_dt.date()}: ${buy_price:.2f}")
                st.write(f"Sell {chosen_variable} at {sell_dt.date()}: ${sell_price:.2f}")
                st.write(f"Crypto units bought for ${investment_amount}: {amount_bought:.4f} {chosen_variable}")
                st.write(f"Value of holding on {sell_dt.date()}: ${total_value:.2f}")

                # Calculate profit/loss
                profit_loss = total_value - investment_amount
                ret_on_invest = (profit_loss/investment_amount) * 100
                outcome = "Profit" if profit_loss > 0 else "Loss" if profit_loss < 0 else "Break even"
                st.write(f"Result: {outcome}")
                st.write(f"Total {outcome} of: ${profit_loss:.2f}")
                st.write(f"ROI: {ret_on_invest:.2f}%")
            else:
                st.write("One or both of the selected dates are not available in the data.")

        # *******************************************************
        # --- New Section: Simulate Investment Qunatity on a Specific Date ---
        st.markdown("----------------------------------------") 
        st.markdown("**Trading Calculation Based on Quantity Bought**")
        st.markdown("***Enable user to see their profit, Loss and ROI Based on the Quantity bought,Date of buy and sell***")
        #st.markdown("            ") 
        #st.markdown("            ")
# Add input for quantity of coins
        quantity = st.number_input("Enter the quantity to buy:", min_value=1, step=1, value=1)
# Add date input with validation
        buy_date = st.date_input(
            "Select a buy date (between {} and {}):".format(min_date, max_date),
            value=min_date,
            min_value=min_date,
            max_value=max_date,
            key='buy_date'
        )

        sell_date = st.date_input(
            "Select a sell date (between {} and {}):".format(min_date, max_date),
            value=max_date,
            min_value=min_date,
            max_value=max_date,
            key='sell_date'
        )

        # Add input for quantity of coins
        # quantity = st.number_input("Enter the quantity to buy:", min_value=1, step=1, value=1)

        if st.button("Calculate Trading Outcome"):
# Convert to datetime for matching
            buy_date_dt = pd.to_datetime(buy_date)
            sell_date_dt = pd.to_datetime(sell_date)

# Check if dates are in the data
            full_df_dates = full_df.index.date

            if buy_date_dt.date() in full_df_dates and sell_date_dt.date() in full_df_dates:
    # Find the indices of buy and sell dates
                buy_idx = list(full_df.index.date).index(buy_date_dt.date())
                sell_idx = list(full_df.index.date).index(sell_date_dt.date())

    # Get actual datetimes
                buy_dt = full_df.index[buy_idx]
                sell_dt = full_df.index[sell_idx]

    # Retrieve prices
                buy_price = full_df.loc[buy_dt, f'{chosen_variable}']
                sell_price = full_df.loc[sell_dt, f'{chosen_variable}']

                Invest_Amt = buy_price * quantity
                Revenue_Amt = sell_price * quantity

    # Calculate profit
                profit = (sell_price - buy_price) * quantity

                roi = (profit/(sell_price * quantity)) * 100

                if profit > 0:
                    outcome="Profit"
                elif profit <0:
                    outcome="Loss"
                else:
                    outcome="Break even"

                st.write(f"Buy {chosen_variable} on {buy_dt.date()}: ${buy_price:.2f}")
                st.write(f"Total Investment Amount for {chosen_variable} on {buy_dt.date()}: ${Invest_Amt:.2f}")
                st.write(f"Sell {chosen_variable} on {sell_dt.date()}: ${sell_price:.2f}")
                st.write(f"Total Revenue Amount for {chosen_variable} on {sell_dt.date()}: ${Revenue_Amt:.2f}")
                st.write(f"{outcome} = ${profit:.2f}")
                st.write(f"ROI: {roi:.2f}%")
            else:
                st.write("One or both dates are not in the data.")







#buy_sell_signal()