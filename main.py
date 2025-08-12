import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import datetime
import pmdarima as pm
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from Data_Understanding import raw_crypto_data ,raw_stock_data,raw_crypto_stock_data,Data_For_Null_Analysis,Data_For_Null_Analysis2,missing_data_for_table
from Data_Understanding import Raw_Dimension_table,Data_For_Null_Analysis,imputed_crypto_stock_data,plot_missing_close_columns
from Data_Understanding import scatter_plot_all_data,line_plot_all_data,histogram_all_data,box_plot_all_data,correlation_matrix_all_data
from Data_Understanding import imputed_raw_crypto_data
from EDA import plot_top_correlations_and_heatmap,plot_crypto_line_chart_with_selection,plot_crypto_histogram,plot_crypto_histogram_with_bell_curve
from EDA import plot_moving_average,plot_ema,plot_box_by_month_year,univariate_stats_rounded,plot_crypto_buy_signals,plot_ets_forecast
from Data_Grouping import pivot_crypto_data,pca_to_show,cluster_df,styled_html,pca_df,cluster_features
import plotly.express as px
from arima_model_no_transformation import run_crypto_arima_analysis
from arima_model_with_transformation import crypto_arima_analysis_with_data_transformation
from lstm_no_scale import lstm_no_scaled
from lstm_scaled import lstm_scaled
from fb_prophet import run_prophet_forecast
from svr_no_scaling import svr_model_no_scaling
from svr_scaling import svr_model_with_scaling
from holt_winter import holt_winter
from ensemble import ensembled_method
from Buy_Sell_Signal import buy_sell_signal


import warnings
warnings.simplefilter("ignore", FutureWarning)





# App Title and Sidebar Layout
st.set_page_config(page_title="Solent Intelligence(SOLiGence)", layout="wide", initial_sidebar_state="expanded")
st.title("\U0001F680 Welcome to SOLiGence Intelligent financial trading platform")
st.sidebar.title("\U0001F4C8 Menu")

# Logging Section
log_data = []  # Initialize a log to track user activities

def add_log(action):
    log_data.append({"action": action, "timestamp": datetime.datetime.now()})

def download_log():
    return pd.DataFrame(log_data)

# Login Section
#with st.sidebar.form("login_form"):
#    st.header("Login")
 #   username = st.text_input("Username")
 #   email = st.text_input("Email")
 #   password = st.text_input("Password", type="password")
 #   login_button = st.form_submit_button("Login")

#if login_button:
#    if username and email and password:
#        st.sidebar.success("Login successful!")
#        add_log(f"User {username} logged in.")
#    else:
#        st.sidebar.warning("Please fill out all fields.")




# Main menu
menu = st.sidebar.radio(
    "Select an Option:",
    [
        "Introduction",
        "Data Understanding",
        "Data Grouping",
        "Exploratory Data Analysis",
        "Model Training",
        "Trading Signal"
    ],
    key="main_menu_radio"
)

if menu == "Introduction":
    st.markdown("------")  
    st.markdown("  ")  
    st.header("Introduction")
    st.write("""Welcome to SOLiGence, an innovative platform for financial data analysis and trading insights.
    Use the sidebar to navigate through different features and explore your data, build models, and perform clustering.""")
# Data Understanding
elif menu == "Data Understanding":
    st.markdown("------")  
    st.markdown("  ") 
    st.header("Data Understanding")
    # Sub-menu for Data Understanding
    data_submenu = st.radio(
        "Choose a sub-section:",
        ["Overview", "Data Dimensions", "Missing Values","Explore All Data(Porpulation)"],
        key='data_understanding_submenu'
    )
    # Overview sub section
    if data_submenu == "Overview":
        st.subheader("Crypto Data Overview")
        st.write("Data Source: Yahoo Finance obtained from https://uk.finance.yahoo.com/markets/crypto/all/")
        st.write("Data(porpulation) contains daily metrics of selected 30 crypto currencies and 8 stocks for the last 365 days,metrics are :")
        st.write("1-Daily Open Price")
        st.write("2-Daily Close price")
        st.write("3-Daily Low Price")
        st.write("4-Daily High price")
        st.write("5-Daily Traded Volume")
        st.markdown("------") 
        st.markdown("**Selected crypto are:**")
        st.markdown("***Punk Vault(PUNK), Bitcoin(BTC), Bitcoin BEP2(BTCB), Function(FBTC),   Universal BTC(UNIBTC), Osmosis allBTC(ALLBTC), PAX Gold(PAXG)***")
        st.markdown("***Tether Gold(XAUT), Liquid Staked ETH (LSETH), Wrapped Beacon(WBETH), WETH(WETH), Ethereum(ETH), Pandora, BNB, Bitcoin Cash(BCH)***") 
        st.markdown("***Aave, Solana(SOL), Litecoin(LTC), Zcash(ZEC), Dash, Avalanche(AVAX), Ethereum Classic(ETC), Chainlink(LINK), Neo, Cosmos(ATOM)***") 
        st.markdown("***Polkadot(DOT), Filecoin(FIL), XRP, FTX Token(FTT), Theta Network(HETA)***")  
        st.markdown("   ")  
    #download Raw stock data section
        raw_crypto_data_for_download = raw_crypto_data.to_csv(index=False).encode('utf-8')
    # Add download button
        st.download_button(
        label="Download raw crpto currency data obtained from yahoo finance here",
        data=raw_crypto_data_for_download,
        file_name="raw_crypto_dataset.csv",
        mime="text/csv"
         )
        st.markdown("------")  
        st.markdown("**Selected stock are:**") 
        st.markdown("***Apple(AAPL), Alphabet(GOOGL), Microsoft(MSFT), Amazon(AMZN), Meta(META), Tesla(TSLA), Barclays(BCS),  HSBC(HSBC)***")  
        st.markdown("   ")  
    #download Raw stock data section
        raw_stock_data_for_download = raw_stock_data.to_csv(index=False).encode('utf-8')
    # Add download button
        st.download_button(
        label="Download raw stock data obtained from yahoo finance here",
        data=raw_stock_data_for_download,
        file_name="raw_stock_dataset.csv",
        mime="text/csv"
         )
    # Data Dimension sub section
    elif data_submenu == "Data Dimensions":
        st.subheader("Data Dimensions")
        st.table(Raw_Dimension_table)
    # Missing Data Sub Section
    elif data_submenu == "Missing Values":
        st.subheader("Missing Values Analysis")
        st.markdown("------") 
        st.markdown("   ") 
        st.table(missing_data_for_table)
        st.markdown("------") 
        st.markdown("   ") 
        #plot_missing_close_columns(Data_For_Null_Analysis)
    # Porpulation exploration
    elif data_submenu == "Explore All Data(Porpulation)":
        st.subheader("Gain insight on the whole data set")
        eda1_submenu = st.radio(
            "Choose any below to gain more understanding of the dataset:",
            ["Explore relationship", "Explore Trend over time", "Explore Distribution",
             "Compare Univariate stats by month","Strenth of The relationship"],
             key='eda1_sub_menu'
        )
        st.markdown("---")  # Separator
        if eda1_submenu == "Explore relationship":
            st.subheader("Scatter plot,show the relationship of the two selected variables based on selected metrics")
            st.markdown("   ") 
            scatter_plot_all_data(imputed_crypto_stock_data)
        elif eda1_submenu == "Explore Trend over time":
            st.subheader("Line chat; show trend over time for selected variable based on selected metrics")
            st.markdown("   ") 
            line_plot_all_data(imputed_crypto_stock_data)
        elif eda1_submenu == "Explore Distribution":
            st.subheader("Distribution of selected variable based on selected Metric")
            st.markdown("   ") 
            histogram_all_data(imputed_crypto_stock_data)
        elif eda1_submenu == "Compare Univariate stats by month":
            st.subheader("Compare univariate stats by each month")
            st.markdown("   ") 
            box_plot_all_data(imputed_crypto_stock_data)    
        elif eda1_submenu == "Strenth of The relationship":
            st.subheader("Test strength of relationship between all column in data ")
            st.markdown("   ") 
            correlation_matrix_all_data(imputed_crypto_stock_data)
# Data Grouping section           
elif menu == "Data Grouping":
    st.markdown("------")  
    st.markdown("  ") 
    st.header("Data Preprocessing and Grouping")
    st.markdown("-----")
    st.markdown("   ")
    st.subheader("Data Frame of PCA output, 1st 5 row")
    st.table(pca_to_show)
    st.markdown("   ")
    #download pca data section
    csv_data_pca_output = pca_df.to_csv(index=False).encode('utf-8')
    # Add download button
    st.download_button(
    label="Download Full PCA output data",
    data=csv_data_pca_output,
    file_name="PCA_output_data.csv",
    mime="text/csv"
    )
    st.markdown("   ")
    #download PIVOTED data section
    pivot_crypto_data_for_download = pivot_crypto_data.to_csv(index=False).encode('utf-8')
    # Add download button
    st.download_button(
    label="Download pivot raw data used for PCA Here",
    data=pivot_crypto_data_for_download,
    file_name="pivot_crypto_data_for_pca.csv",
    mime="text/csv"
    )
    #----------------------------------------------
    st.markdown("   ")
    st.markdown("-----")
    st.subheader("Clustering Output, Showing member of each cluster( Crptocurrency and their cluster )")
    st.markdown(styled_html, unsafe_allow_html=True)
    #download data cluster output---------
    #st.markdown("-----")
    st.markdown("   ")
    csv_data_cluster_output = cluster_features.to_csv(index=False).encode('utf-8')
    # Add download button
    st.download_button(
    label="Download Full cluster output data",
    data=csv_data_cluster_output,
    file_name="cluster_output_data.csv",
    mime="text/csv"
    )
elif menu == "Exploratory Data Analysis":
    st.markdown("------")  
    st.markdown("  ") 
    st.header("Exploratory Data Analysis")
    # Sub-menu for Data Understanding
    eda_submenu = st.radio(
        "Choose a sub-section of EDA:",
        ["Overview", "Correlation Analysis", "Temporal Structure Exploration","Distribution","Simple Moving Average",
         "Potential Buy/Sell Signal","Exponential Moving Average","Potential Buy/Sell Signal(With Exponential Moving Average)",
         "Box Plot"],#"Summary Statistics"],
         key='eda_sub_menu'
    )
    st.markdown("------")
    if eda_submenu == "Overview":
        st.subheader("Exploratory Analysis Overview")
        st.write("To gain insight and understanding on the four selected crypto currencies selected such as:")
        st.write("1-Trends and patterns")
        st.write("2-Interesting relationships between eachof the four selected and other crypto currencies ")
        st.write("3-Distribution,skewness,anomalous event and behavious over time")

        st.markdown("**Note:** ONLY Closed price of each of the cyrpto currencies are used here")
        st.markdown("------") 
        st.markdown("**Selected crypto currencies per cluster are:**")
        st.markdown("***Cluster 1 :*** PAX Gold(PAXG-USD)")
        st.markdown("***Cluster 1 :*** Bitcoin(BTC-USD)")
        st.markdown("***Cluster 1 :*** Polkadot(DOT-USD)")
        st.markdown("***Cluster 1 :*** Punk Vault(PUNK-USD)")
    elif eda_submenu == "Correlation Analysis":
        st.subheader("Correlation Analysis Of Selected Cryptocurrency")
        plot_top_correlations_and_heatmap(imputed_raw_crypto_data)
    elif eda_submenu == "Temporal Structure Exploration":
        st.subheader("Temporal Structure Visualisation Of Selected Cryptocurrency")
        plot_crypto_line_chart_with_selection(imputed_raw_crypto_data)
    elif eda_submenu == "Distribution":
        st.subheader("Distribution Of Selected Cryptocurrency")
        plot_crypto_histogram(imputed_raw_crypto_data)
        st.markdown("   ")
        st.markdown("-----")
        st.subheader("Statistical analysis to show Central Tendency, Dispersion,Distribution Of Selected Cryptocurrency")
        st.table(univariate_stats_rounded)
    elif eda_submenu == "Simple Moving Average":
        st.subheader("Distribution Change Over Time Over time: Simple Moving Average")
        plot_moving_average(imputed_raw_crypto_data)
    elif eda_submenu == "Potential Buy/Sell Signal":
        st.subheader("EDA To show potential period to buy or sell using moving average")
        plot_crypto_buy_signals(imputed_raw_crypto_data)
    elif eda_submenu == "Exponential Moving Average":
        st.subheader("Distribution Change Over Time Over time: Exponential Moving Average")
        plot_ema(imputed_raw_crypto_data)
    
    elif eda_submenu == "Potential Buy/Sell Signal(With Exponential Moving Average)":
        st.subheader("EDA To show potential period to buy or sell Exponential Moving Average")
        plot_ets_forecast(imputed_raw_crypto_data)

    elif eda_submenu == "Box Plot":
        st.subheader("Compare monthly unvariate (Median,Q1,Q3,outliers) statistic Of Selected Cryptocurrency")
        plot_box_by_month_year(imputed_raw_crypto_data)
    #elif eda_submenu == "Summary Statistics":
        #st.subheader("Statistical analysis to show Central Tendency, Dispersion,Distribution Of Selected Cryptocurrency")
        #st.table(univariate_stats_rounded)
    #else:
       # plot_crypto_buy_signals(imputed_raw_crypto_data)
elif menu == "Model Training":
    st.markdown("------")  
    st.markdown("  ") 
    st.header("ML Model Training")
    ml_submenu=st.radio(
        "Choose a sub-section of ML Model to view model training and test:",
        ["Arima(Auto Arima)","LSTM","FB Prophet","Support Vector Machine(SVR)","Holt Winter","Ensembled Method"],
        key='ml_sub_menu'
    )
    st.markdown("            ") 
    st.markdown("------") 
    if ml_submenu=="Arima(Auto Arima)":
        arima_submenu=st.radio(
            "Choose a sub-section of Arima Model:",
            ["Arima model without data transformation","Arima model with data transformation"],
            key='arima_ml_sub_menu'
            )
        st.markdown("            ") 
        st.markdown("------") 
        if arima_submenu == "Arima model without data transformation":
            run_crypto_arima_analysis()
        elif arima_submenu == "Arima model with data transformation":
            crypto_arima_analysis_with_data_transformation()
    elif ml_submenu=="LSTM":
        lstm_choice=st.radio(
            " Please choose one of the LSTM Models:",
            ["LSTM no data scaling","LSTM with data Scaling"],
            key="lstm_variant"
        )
        st.markdown("            ") 
        st.markdown("------") 
        if lstm_choice=="LSTM no data scaling":
            lstm_no_scaled()
        else:
            lstm_scaled()
    elif ml_submenu=="FB Prophet":
        run_prophet_forecast()
    elif ml_submenu=="Support Vector Machine(SVR)":
        choose_svr=st.radio(
            "Please choose one of the SVR Models to train and Test:",
            ["SVR No Data Scaling","SVR With Data Scaling"],
            key ="svr_to_choose"
            )
        st.markdown("            ") 
        st.markdown("------")
        if choose_svr== "SVR No Data Scaling":
            svr_model_no_scaling()
        else:
            svr_model_with_scaling() 
    elif ml_submenu=="Holt Winter":
        holt_winter()
    else:
        ensembled_method()
else:
    st.markdown("------")  
    st.markdown("  ") 
    #st.header("Trading Signal/ Insight")
    buy_sell_signal()


        




     


