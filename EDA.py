import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from Data_Understanding import imputed_raw_crypto_data
import plotly.graph_objects as go
import statsmodels.api as sm
#from statsmodels.tsa.holtwinters import ExponentialSmoothing



def plot_top_correlations_and_heatmap(data):
    crypto_close_columns = [col for col in data.columns if 'Close' in col]
    crypto_selected_columns = ['Date'] + crypto_close_columns
    crypto_data_for_pivot = data[crypto_selected_columns].copy()
    # Remove the word 'Close' from column names
    crypto_data_for_pivot.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)

    # List of dependent variables
    dependent_vars = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']

    # Streamlit selectbox for user selection
    selected_dependent_var = st.selectbox('Select Dependent Variable:', dependent_vars)

    # Exclude 'Date' for independent variable calculation
    excluded_columns = ['Date']

    # Compute independent variables
    independent_vars = [col for col in crypto_data_for_pivot.columns 
                        if col not in excluded_columns + [selected_dependent_var]]

    # Calculate correlations
    correlations = crypto_data_for_pivot[independent_vars + [selected_dependent_var]].corr()[selected_dependent_var].drop(selected_dependent_var)

    # Prepare DataFrame for top 4 correlated variables
    correlation_df = correlations.reset_index()
    correlation_df.columns = ['Coin', 'Correlation']
    correlation_df['CorrelationAbs'] = correlation_df['Correlation'].abs()

    # Get top 4 correlated variables
    top_4 = correlation_df.sort_values(by='CorrelationAbs', ascending=False).head(4)
    top_4_vars = top_4['Coin'].tolist()

    # Plot bar chart of top 4 correlations
    fig_bar = px.bar(
        top_4,
        x='Coin',
        y='Correlation',
        text='Correlation',
        title='Top 4 Variables Most Correlated with ' + selected_dependent_var,
        labels={'Correlation': 'Correlation Coefficient'}
    )
    st.plotly_chart(fig_bar)

    # Calculate correlation matrix for only top 4 variables
    subset_vars = top_4_vars + [selected_dependent_var]
    corr_subset = crypto_data_for_pivot[subset_vars]
    corr_matrix = corr_subset.corr()

    # Plot heatmap of the top 4 variables
    plt.figure(figsize=(6, 4))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Correlation Matrix of Top 4 Variables + ' + selected_dependent_var)
    st.pyplot(plt)

# Usage example:
#plot_top_correlations_and_heatmap(imputed_raw_crypto_data)


#---------------------------------------Temporal Structure

def plot_crypto_line_chart_with_selection1(data):
    """
    Adds a dropdown to select a cryptocurrency and plots its close price over time.
    """
    # List of dependent variables (cryptocurrencies)
    dependent_vars = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    
    # Streamlit selectbox for user selection
    selected_crypto = st.selectbox('Select Cryptocurrency to Plot:', dependent_vars)

    # Construct column name
    column_name = f"{selected_crypto} Close"
    
    # Check if column exists
    if column_name not in data.columns:
        st.error(f"Column '{column_name}' not found in data.")
        return
    
    # Prepare DataFrame for plotting
    df_plot = data[['Date', column_name]].copy()
    df_plot['Date'] = pd.to_datetime(df_plot['Date'])
    
    # Plot line chart using Plotly for better visualization
    fig = px.line(
        df_plot,
        x='Date',
        y=column_name,
        title=f'{selected_crypto} Close Price Over Time',
        labels={'Date': 'Date', column_name: 'Close Price'}
    )
    st.plotly_chart(fig)

# Call the function in your app to allow user to select and view the line chart
#plot_crypto_line_chart_with_selection(imputed_raw_crypto_data)



def plot_crypto_line_chart_with_selection(data):
    """
    Adds a dropdown to select a cryptocurrency, plots its close price over time,
    and displays seasonal decomposition components.
    """
    # List of dependent variables (cryptocurrencies)
    dependent_vars = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    
    # Streamlit selectbox for user selection
    selected_crypto = st.selectbox('Select Cryptocurrency to Plot:', dependent_vars)

    # Construct column name
    column_name = f"{selected_crypto} Close"
    
    # Check if column exists
    if column_name not in data.columns:
        st.error(f"Column '{column_name}' not found in data.")
        return
    
    # Prepare DataFrame for plotting
    df_plot = data[['Date', column_name]].copy()
    df_plot['Date'] = pd.to_datetime(df_plot['Date'])
    df_plot.set_index('Date', inplace=True)
    
    # Ensure data has no missing values
    ts = df_plot[column_name].dropna()
    
    # Ensure the time series is long enough
    if len(ts) < 24:
        st.warning("Time series too short for seasonal decomposition.")
        return
    
    # Perform seasonal decomposition
    decomposition = sm.tsa.seasonal_decompose(ts, model='additive', period=12)
    
    # Plot original series
    fig_original = px.line(
        ts.reset_index(),
        x='Date',
        y=column_name,
        title=f'{selected_crypto} Close Price Over Time',
        labels={'Date': 'Date', column_name: 'Close Price'}
    )
    st.plotly_chart(fig_original)
    
    # Plot trend component
    trend_df = pd.DataFrame({'Date': ts.index, 'Trend': decomposition.trend})
    fig_trend = px.line(
        trend_df,
        x='Date',
        y='Trend',
        title=f'{selected_crypto} Trend Component',
        labels={'Date': 'Date', 'Trend': 'Trend'}
    )
    st.plotly_chart(fig_trend)
    
    # Plot seasonal component
    seasonal_df = pd.DataFrame({'Date': ts.index, 'Seasonal': decomposition.seasonal})
    fig_seasonal = px.line(
        seasonal_df,
        x='Date',
        y='Seasonal',
        title=f'{selected_crypto} Seasonal Component',
        labels={'Date': 'Date', 'Seasonal': 'Seasonal'}
    )
    st.plotly_chart(fig_seasonal)
    
    # Plot residual component
    residual_df = pd.DataFrame({'Date': ts.index, 'Residual': decomposition.resid})
    fig_residual = px.line(
        residual_df,
        x='Date',
        y='Residual',
        title=f'{selected_crypto} Residual Component',
        labels={'Date': 'Date', 'Residual': 'Residual'}
    )
    st.plotly_chart(fig_residual)


#----------------------- Histogramme 

def plot_crypto_histogram(data):
    """
    Adds a dropdown to select a cryptocurrency and plots a histogram of its close prices.
    """
    # List of dependent variables
    dependent_vars = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    
    # Streamlit selectbox for user selection
    selected_crypto = st.selectbox('Select Cryptocurrency for Histogram:', dependent_vars)

    # Construct the column name
    column_name = f"{selected_crypto} Close"
    
    # Check if column exists
    if column_name not in data.columns:
        st.error(f"Column '{column_name}' not found in data.")
        return
    
    # Extract data
    prices = data[column_name]
    
    # Plot histogram using Plotly for better interactivity
    fig = px.histogram(
        prices,
        nbins=30,
        title=f'{selected_crypto} Close Price Distribution',
        labels={'value': 'Close Price', 'count': 'Frequency'}
    )
    st.plotly_chart(fig)
# Add histogram plotting functionality
#plot_crypto_histogram(imputed_raw_crypto_data)

import numpy as np
from scipy.stats import norm

def plot_crypto_histogram_with_bell_curve(data):
    """
    Adds a dropdown to select a cryptocurrency and plots a histogram with a bell curve overlay.
    """
    # List of dependent variables
    dependent_vars = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    
    # Streamlit selectbox for user selection
    selected_crypto = st.selectbox('Select Cryptocurrency for Histogram with Bell Curve:', dependent_vars)

    # Construct the column name
    column_name = f"{selected_crypto} Close"
    
    # Check if column exists
    if column_name not in data.columns:
        st.error(f"Column '{column_name}' not found in data.")
        return
    
    # Extract data and drop NaNs
    prices = data[column_name].dropna()
    
    # Calculate mean and std for normal distribution
    mu, std = prices.mean(), prices.std()

    # Generate a range of values for the bell curve, same range as data
    x = np.linspace(prices.min(), prices.max(), 100)
    y = norm.pdf(x, mu, std)

    # Plot histogram with Plotly
    fig = px.histogram(
        prices,
        nbins=30,
        histnorm='probability density',
        labels={'value': 'Close Price', 'count': 'Density'},
        title=f'{selected_crypto} Close Price Histogram with Bell Curve'
    )

    # Add the bell curve as a line plot on top
    fig.add_scatter(x=x, y=y, mode='lines', name='Bell Curve', line=dict(color='red'))
    
    st.plotly_chart(fig)
# Add histogram with bell curve
#plot_crypto_histogram_with_bell_curve(imputed_raw_crypto_data)

#------------------------------- moving average---------------------------------


def plot_moving_average(data):
    """
    Plot the close price with a solid line and the moving average with a dashed line
    for a selected cryptocurrency, with window size chosen via slider.
    """
    # List of dependent variables
    dependent_vars = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    selected_crypto = st.selectbox('Select Cryptocurrency for Moving Average:', dependent_vars)
    
    # Slider for window size
    window_size = st.slider('Select Moving Average Window Size:', min_value=5, max_value=30, value=7)
    
    # Construct column name
    column_name = f"{selected_crypto} Close"
    
    # Check if column exists
    if column_name not in data.columns:
        st.error(f"Column '{column_name}' not found in data.")
        return
    
    # Prepare data
    df = data[['Date', column_name]].copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df.sort_values('Date', inplace=True)
    
    # Calculate moving average with user-selected window size
    df['Moving_Avg'] = df[column_name].rolling(window=window_size).mean()
    
    # Plot with Plotly
    fig = px.line(
        df,
        x='Date',
        y=[column_name, 'Moving_Avg'],
        labels={'value': 'Price', 'Date': 'Date'},
        title=f'{selected_crypto} Close Price & {window_size}-Day Moving Average'
    )
    
    # Update traces for line styles
    fig.update_traces(
        selector=0,
        line=dict(dash='solid'),
        name='Close Price'
    )
    fig.update_traces(
        selector=1,
        line=dict(dash='dash'),
        name=f'{window_size}-Day Moving Average'
    )
    
    st.plotly_chart(fig)


#####----------------- exponential moving average



def plot_ema(data):
    """
    Plot the close price and its Exponential Moving Average (EMA) for a selected cryptocurrency,
    with the span (window size) adjustable via a slider.
    """
    # List of dependent variables
    dependent_vars = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    
    # User selects cryptocurrency
    selected_crypto = st.selectbox('Select Cryptocurrency for EMA:', dependent_vars)
    
    # Slider for span/window size
    span_value = st.slider('Select EMA Span (Window Size):', min_value=5, max_value=50, value=7)
    
    # Construct column name
    column_name = f"{selected_crypto} Close"
    
    # Check if column exists
    if column_name not in data.columns:
        st.error(f"Column '{column_name}' not found in data.")
        return
    
    # Prepare data
    df = data[['Date', column_name]].copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df.sort_values('Date', inplace=True)
    
    # Calculate EMA with user-selected span
    df['EMA'] = df[column_name].ewm(span=span_value, adjust=False).mean()
    
    # Plot using Plotly
    fig = px.line(
        df,
        x='Date',
        y=[column_name, 'EMA'],
        labels={'value': 'Price', 'Date': 'Date'},
        title=f'{selected_crypto} Close Price & {span_value}-Day EMA'
    )
    
    # Set line styles
    fig.update_traces(
        selector=0,
        line=dict(dash='solid'),
        name='Close Price'
    )
    fig.update_traces(
        selector=1,
        line=dict(dash='dash'),
        name=f'{span_value}-Day EMA'
    )
    
    st.plotly_chart(fig)

 

#--------- Box plot 

def plot_box_by_month_year(data):
    """
    Creates a box plot of close prices grouped by month and year.
    """
    # List of dependent variables
    dependent_vars = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    
    # Streamlit selectbox for user selection
    selected_crypto = st.selectbox('Select Cryptocurrency for Box Plot:', dependent_vars)
    
    # Construct column name
    column_name = f"{selected_crypto} Close"
    
    # Check if column exists
    if column_name not in data.columns:
        st.error(f"Column '{column_name}' not found in data.")
        return
    
    # Prepare data
    df = data[['Date', column_name]].copy()
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Extract month and year
    df['Month_Year'] = df['Date'].dt.to_period('M').astype(str)
    
    # Plot box plot grouped by Month_Year
    import plotly.express as px
    fig = px.box(
        df,
        x='Month_Year',
        y=column_name,
        title=f'{selected_crypto} Close Prices by Month-Year',
        labels={'Month_Year': 'Month-Year', column_name: 'Close Price'}
    )
    st.plotly_chart(fig)
#plot_box_by_month_year(imputed_raw_crypto_data)




# -------------------------------------------Univariate statistics --------------------------------------
## Select only the close price from the data frame-----------

crypto_close_columns = [col for col in imputed_raw_crypto_data.columns if 'Close' in col]
crypto_selected_columns = ['Date'] + crypto_close_columns
Summary_Stats_Data = imputed_raw_crypto_data[crypto_selected_columns]

# Remove the word close from the columns
Summary_Stats_Data = Summary_Stats_Data.copy()
Summary_Stats_Data.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)



Q1_values = [
    Summary_Stats_Data['PAX Gold'].quantile(0.25),Summary_Stats_Data['Bitcoin'].quantile(0.25),
    Summary_Stats_Data['Polkadot'].quantile(0.25),Summary_Stats_Data['Punk Vault'].quantile(0.25)]

Q3_values = [
    Summary_Stats_Data['PAX Gold'].quantile(0.75),Summary_Stats_Data['Bitcoin'].quantile(0.75),
    Summary_Stats_Data['Polkadot'].quantile(0.75),Summary_Stats_Data['Punk Vault'].quantile(0.75)]
interquartile_range = [Q3 - Q1 for Q3, Q1 in zip(Q3_values, Q1_values)]

univariate_stats = pd.DataFrame({
    'Cryptocurrency': ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault'],
    'Mean': [Summary_Stats_Data['PAX Gold'].mean(),Summary_Stats_Data['Bitcoin'].mean(),
            Summary_Stats_Data['Polkadot'].mean(),Summary_Stats_Data['Punk Vault'].mean() ],
    'Median': [
        Summary_Stats_Data['PAX Gold'].median(),Summary_Stats_Data['Bitcoin'].median(),
        Summary_Stats_Data['Polkadot'].median(),Summary_Stats_Data['Punk Vault'].median()],
    'Skewness': [
        Summary_Stats_Data['PAX Gold'].skew(),Summary_Stats_Data['Bitcoin'].skew(),
        Summary_Stats_Data['Polkadot'].skew(),Summary_Stats_Data['Punk Vault'].skew()],
    'Kurtosis': [
        Summary_Stats_Data['PAX Gold'].kurt(),Summary_Stats_Data['Bitcoin'].kurt(),
        Summary_Stats_Data['Polkadot'].kurt(),Summary_Stats_Data['Punk Vault'].kurt()],
    'Standard Deviation': [
        Summary_Stats_Data['PAX Gold'].std(),Summary_Stats_Data['Bitcoin'].std(),
        Summary_Stats_Data['Polkadot'].std(),Summary_Stats_Data['Punk Vault'].std()],
    'Variance': [
        Summary_Stats_Data['PAX Gold'].var(),Summary_Stats_Data['Bitcoin'].var(),
        Summary_Stats_Data['Polkadot'].var(),Summary_Stats_Data['Punk Vault'].var()],
    'Q1': [
        Summary_Stats_Data['PAX Gold'].quantile(0.25),Summary_Stats_Data['Bitcoin'].quantile(0.25),
        Summary_Stats_Data['Polkadot'].quantile(0.25),Summary_Stats_Data['Punk Vault'].quantile(0.25) ],
    'Q3': [
        Summary_Stats_Data['PAX Gold'].quantile(0.75),Summary_Stats_Data['Bitcoin'].quantile(0.75),
        Summary_Stats_Data['Polkadot'].quantile(0.75),Summary_Stats_Data['Punk Vault'].quantile(0.75)],
    'interquartile_range': interquartile_range
})

univariate_stats_rounded = univariate_stats.round(3)
univariate_stats_rounded.set_index('Cryptocurrency', inplace=True)
univariate_stats_rounded




# -------------------------- buy sell signal moving average

def plot_crypto_buy_signals(data):
    """
    Plot the close price with a solid line, the moving average with a dashed line,
    and highlight points where price dips below the moving average as buy signals.
    """
    # List of dependent variables
    dependent_vars = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    
    # User selection
    selected_crypto = st.selectbox('Select Cryptocurrency for Moving Average:', dependent_vars)
    window_size = st.slider('Select Moving Average Window Size:', 7, 30,14)
    column_name = f"{selected_crypto} Close"
    
    if column_name not in data.columns:
        st.error(f"Column '{column_name}' not found.")
        return
    
    df = data[['Date', column_name]].copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df.sort_values('Date', inplace=True)

    df['Moving_Avg'] = df[column_name].rolling(window=window_size).mean()

    # Find buy signals (price dips below MA)
    buy_signals = df[df[column_name] < df['Moving_Avg']]

    # Find sell signals: price rises above MA
    sell_signals = df[df[column_name] > df['Moving_Avg']]

    # Create Plotly figure
    fig = go.Figure()

    # Plot price line
    fig.add_trace(go.Scatter(x=df['Date'], y=df[column_name],
                             mode='lines', name='Price',
                             line=dict(dash='solid', color='blue')))
    
    # Plot moving average
    fig.add_trace(go.Scatter(x=df['Date'], y=df['Moving_Avg'],
                             mode='lines', name=f'{window_size}-Day MA',
                             line=dict(dash='dash', color='orange')))
    
    # Plot buy signals
    fig.add_trace(go.Scatter(
        x=buy_signals['Date'],
        y=buy_signals[column_name],
        mode='markers',
        name='Buy Signal',
        marker=dict(color='red', symbol='triangle-down', size=6)
    ))

        # Plot sell signals
    fig.add_trace(go.Scatter(
        x=sell_signals['Date'],
        y=sell_signals[column_name],
        mode='markers',
        name='Sell Signal',
        marker=dict(color='green', symbol='triangle-up', size=6)
    ))



    # Update layout
    fig.update_layout(title=f"{selected_crypto} Price & {window_size}-Day Moving Average",
                      xaxis_title='Date', yaxis_title='Price')

    # Show plot in Streamlit
    st.plotly_chart(fig)

# -----------------------Buy Sell exponentiall moving average




def plot_ets_forecast(data):
    """
    Plot close price with EMA, highlight buy and sell signals.
    """

        # List of dependent variables
    dependent_vars = ['PAX Gold', 'Bitcoin', 'Polkadot', 'Punk Vault']
    
    # User selection
    selected_crypto = st.selectbox('Select Cryptocurrency for Moving Average:', dependent_vars)
    column_name = f"{selected_crypto} Close"
    
    if column_name not in data.columns:
        st.error(f"Column '{column_name}' not found.")
        return
    
    # List of columns with 'Close'
    #crypto_columns = [col for col in data.columns if 'Close' in col]
    #cryptos = [col.replace(' Close', '') for col in crypto_columns]
    
    # User crypto selection
    #selected_crypto = st.selectbox('Select Cryptocurrency:', cryptos)
    # Slider for EMA span
    span_value = st.slider('Select EMA span:', min_value=5, max_value=50, value=14, step=1)
    
    # Column name
    column_name = f"{selected_crypto} Close"
    if column_name not in data.columns:
        st.error(f"Column '{column_name}' not found in data.")
        return
    
    # Prepare data
    df = data[['Date', column_name]].copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df.sort_values('Date', inplace=True)
    
    # Calculate EMA
    df['EMA'] = df[column_name].ewm(span=span_value, adjust=False).mean()
    
    # Identify buy signals (price dips below EMA)
    buy_signals = df[df[column_name] < df['EMA']]
    # Identify sell signals (price rises above EMA)
    sell_signals = df[df[column_name] > df['EMA']]
    
    # Plot with Plotly
    fig = go.Figure()
    # Price line
    fig.add_trace(go.Scatter(x=df['Date'], y=df[column_name],
                             mode='lines', name='Price',
                             line=dict(dash='solid', color='blue')))
    # EMA line
    fig.add_trace(go.Scatter(x=df['Date'], y=df['EMA'],
                             mode='lines', name=f'{span_value}-Day EMA',
                             line=dict(dash='dash', color='orange')))
    # Buy signals
    fig.add_trace(go.Scatter(
        x=buy_signals['Date'],
        y=buy_signals[column_name],
        mode='markers',
        name='Buy Signal',
        marker=dict(color='red', symbol='triangle-down', size=6)
    ))
    # Sell signals
    fig.add_trace(go.Scatter(
        x=sell_signals['Date'],
        y=sell_signals[column_name],
        mode='markers',
        name='Sell Signal',
        marker=dict(color='green', symbol='triangle-up', size=8)
    ))
    
    # Layout
    fig.update_layout(title=f"{selected_crypto} Price & {span_value}-Day EMA with Buy/Sell Signals",
                      xaxis_title='Date', yaxis_title='Price')
    
    # Render in Streamlit
    st.plotly_chart(fig)
