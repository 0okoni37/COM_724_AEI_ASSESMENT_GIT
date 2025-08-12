from Crypto_Data_Collection import raw_crypto_data 
from Stocks_Data_Collection import  raw_stock_data
import pandas as pd
import streamlit as st
import pandas as pd
import plotly.express as px


#------------------------------------------- Data Quanitity or Amount of data Raw_crypto_data---------------------------------------------

raw_crypto_stock_data= pd.merge(raw_crypto_data , raw_stock_data, on='Date', how='left')  
# Get the dimensions of each data frame
CryptoRawDimensions = raw_crypto_data.shape
StockRawDimensions = raw_stock_data.shape
CombinedRawDimension=raw_crypto_stock_data.shape
    # Create a data frame to hold the dimensions

Raw_Dimension_table=pd.DataFrame({
    'DataFrame Name': ['Crypto Data','Stock Data','Crypto And Stock Data'],
    'Rows Count' : [CryptoRawDimensions[0],StockRawDimensions[0],CombinedRawDimension[0]],
    'Column Count' : [CryptoRawDimensions[1],StockRawDimensions[1],CombinedRawDimension[1]]
})

from prettytable import PrettyTable

# Create a PrettyTable object
table_pretty1 = PrettyTable()

# Adding columns to the table
table_pretty1.field_names = Raw_Dimension_table.columns.tolist()

for ida, row in Raw_Dimension_table.iterrows():
    table_pretty1.add_row(row.tolist())

# Print the table
print(f"""
Dimensions or shape of Cryto Data Frame
{table_pretty1}
""")


null_columns_crypto = [col for col in raw_crypto_data.columns if raw_crypto_data[col].isnull().all()]
print(null_columns_crypto)

null_columns_stock = [col for col in raw_stock_data.columns if raw_stock_data[col].isnull().all()]
print(null_columns_stock)

raw_crypto_stock_data.to_csv('raw_combined_data.csv',index=False)

Raw_Dimension_table.set_index('DataFrame Name',inplace=True)
# -----------------------------Plot missing values-----------------------------------------------------------

print("Missing values per column:")
print(raw_crypto_stock_data.isnull().sum()) 

import matplotlib.pyplot as plt

# Filter columns that contain 'close'
close_columns = [col for col in raw_crypto_stock_data.columns if 'close' in col.lower()]

# Calculate percentage of missing data for 'close' columns
missing_percent = raw_crypto_stock_data[close_columns].isnull().mean() * 100

# Select top 10 'close' columns with highest missing data percentage
top10_missing = missing_percent.sort_values(ascending=False).head(10)

# Plot
plt.figure(figsize=(6, 6))
ax = top10_missing.plot(kind='bar')
plt.ylabel('Percentage of Missing Data (%)')
plt.title('Missing Data Plot')
plt.xticks(rotation=45)

# Add labels on each bar
for p in ax.patches:
    height = p.get_height()
    ax.annotate(f'{height:.1f}%', 
                (p.get_x() + p.get_width() / 2, height),
                ha='center', va='bottom', fontsize=8)

plt.show()

#----------------------------------------polt missing data --------
import plotly.graph_objects as go
import pandas as pd
import streamlit as st
import numpy as np

# Create a copy of the data frame for use in this purpose
#Data_For_Null_Analysis=pd.DataFrame(raw_crypto_stock_data)
Data_For_Null_Analysis=pd.DataFrame(raw_crypto_data)
Data_For_Null_Analysis.replace('', np.nan, inplace=True)
Data_For_Null_Analysis.replace("NA", np.nan, inplace=True)

def plot_missing_close_columns(dataframe, top_n=10):
    # Filter columns containing 'close'
    close_columns = [col for col in dataframe.columns if 'close' in col.lower()]

    # Calculate percentage of missing values
    missing_percent = dataframe[close_columns].isnull().mean() * 100

    # Select top N columns with the highest missing percentage
    top_missing = missing_percent.sort_values(ascending=False).head(top_n)

    # Plotly bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=top_missing.index,
            y=top_missing.values,
            text=[f'{v:.1f}%' for v in top_missing.values],
            textposition='auto'
        )
    ])

    # Update layout
    fig.update_layout(
        yaxis_title='Percentage of Missing Data (%)',
        title=f'Missing data plot'
    )

    # Display in Streamlit
    st.plotly_chart(fig)

# missing data table
Data_For_Null_Analysis2=pd.DataFrame(raw_crypto_stock_data)
#Data_For_Null_Analysis=pd.DataFrame(raw_crypto_data)
Data_For_Null_Analysis2.replace('', np.nan, inplace=True)
Data_For_Null_Analysis2.replace("NA", np.nan, inplace=True)
missing_data_for_table = pd.DataFrame({
    'Column Name': Data_For_Null_Analysis2.columns,
    'No Of Rows': len(Data_For_Null_Analysis2),
    'No Of Rows Without NA': Data_For_Null_Analysis2.notna().sum(),
    'Percentage Of Rows Without NA': (Data_For_Null_Analysis2.notna().mean() * 100).round(1).astype(str) + '%',
    'No Of Rows With NA': Data_For_Null_Analysis2.isna().sum(),
    'Percentage Of Rows With_NA': (Data_For_Null_Analysis2.isna().mean() * 100).round(1).astype(str) + '%'
})

missing_data_for_table.set_index('Column Name', inplace=True)

# Sort by No_Of_Rows_Without_NA in descending order
missing_data_for_table.sort_values(by='No Of Rows With NA', ascending=False, inplace=True)
#--------------------- Data Imputation-------------------------------------------

#------------------------ Method 2 : Mean and Mode -----------------------------------------------

imputed_crypto_stock_data = pd.DataFrame(raw_crypto_stock_data) 
imputed_crypto_stock_data.fillna(imputed_crypto_stock_data.mean(), inplace=True)
imputed_crypto_stock_data.to_csv('imputed_combined_data.csv',index=False)


imputed_raw_crypto_data = pd.DataFrame(raw_crypto_data ) 
imputed_raw_crypto_data .fillna(imputed_raw_crypto_data.mean(), inplace=True)
imputed_raw_crypto_data.to_csv('impute_raw_crypto_data .csv',index=False)


imputed_raw_stock_data = pd.DataFrame(raw_stock_data ) 
imputed_raw_stock_data .fillna(imputed_raw_stock_data.mean(), inplace=True)
imputed_raw_stock_data.to_csv('impute_raw_stock_data .csv',index=False)  

# Count missing per column
print("Missing values per column:")
print(imputed_crypto_stock_data.isnull().sum())

#--------------------Scatter plot--------


def scatter_plot_all_data(imputed_crypto_stock_data):
    if imputed_crypto_stock_data is not None and not imputed_crypto_stock_data.empty:
        # List of cryptocurrencies
        cryptos = sorted(set(col.split(' ')[0] for col in imputed_crypto_stock_data.columns))
        metrics = ['Open','Close']


        #st.markdown("---")  # Separator

        #st.subheader("Scatter plot,show the relationship of the two selected variables based on selected metrics")
        #st.markdown("    ") 
        # Scatter Plot
        crypto_x_scatter = st.selectbox("Select first cryptocurrency for scatter plot", cryptos, key='scatter_x')
        crypto_y_scatter = st.selectbox("Select second cryptocurrency for scatter plot", cryptos, key='scatter_y', index=1)
        metric_scatter = st.selectbox("Select metric for scatter plot", metrics, key='scatter_metric')

        col_x_scatter = f"{crypto_x_scatter} {metric_scatter}"
        col_y_scatter = f"{crypto_y_scatter} {metric_scatter}"

        if col_x_scatter in imputed_crypto_stock_data.columns and col_y_scatter in imputed_crypto_stock_data.columns:
            df_scatter = imputed_crypto_stock_data.reset_index()
            fig_scatter = px.scatter(
                df_scatter,
                x=col_x_scatter,
                y=col_y_scatter,
                hover_data=['Date'],
                labels={
                    col_x_scatter: f"{crypto_x_scatter} {metric_scatter}",
                    col_y_scatter: f"{crypto_y_scatter} {metric_scatter}"
                },
                title=f"{crypto_x_scatter} vs {crypto_y_scatter} ({metric_scatter})"
            )
            st.plotly_chart(fig_scatter)
        else:
            st.write("Selected data not available for scatter plot.")

        st.markdown("---")  # Separator



#--------------------Line plot--------


def line_plot_all_data(imputed_crypto_stock_data):
    """
    Displays a line chart of a single selected cryptocurrency with a chosen metric over time.
    """
    if imputed_crypto_stock_data is not None and not imputed_crypto_stock_data.empty:
        # Extract list of cryptocurrencies
        cryptos = sorted(set(col.split(' ')[0] for col in imputed_crypto_stock_data.columns))
        metrics = ['Open', 'Close']

        # User select cryptocurrency
        crypto_choice = st.selectbox("Select cryptocurrency", cryptos)

        # User select metric
        metric_choice = st.selectbox("Select metric", metrics)

        # Construct the column name
        selected_col = f"{crypto_choice} {metric_choice}"

        if selected_col in imputed_crypto_stock_data.columns:
            df_time = imputed_crypto_stock_data.reset_index()
            df_time['Date'] = pd.to_datetime(df_time['Date'])
            fig = px.line(
                df_time,
                x='Date',
                y=selected_col,
                title=f"{selected_col} over Time"
            )
            st.plotly_chart(fig)
        else:
            st.write("Selected data not available for plotting.")

        st.markdown("---")  # Separator
    else:
        st.write("Processed data not found or empty.")


#----- Histogramm----


def histogram_all_data(imputed_crypto_stock_data):
    """
    Displays a histogram of a selected cryptocurrency's metric (Open or Close).
    """
    if imputed_crypto_stock_data is not None and not imputed_crypto_stock_data.empty:
        # Extract list of cryptocurrencies
        cryptos = sorted(set(col.split(' ')[0] for col in imputed_crypto_stock_data.columns))
        metrics = ['Open', 'Close']

        # User select cryptocurrency
        crypto_choice = st.selectbox("Select cryptocurrency", cryptos, key='hist_crypto')

        # User select metric
        metric_choice = st.selectbox("Select metric", metrics, key='hist_metric')

        # Construct column name
        selected_col = f"{crypto_choice} {metric_choice}"

        if selected_col in imputed_crypto_stock_data.columns:
            df_hist = imputed_crypto_stock_data.reset_index()
            fig = px.histogram(
                df_hist,
                x=selected_col,
                nbins=30,
                title=f"Distribution of {crypto_choice} {metric_choice}"
            )
            st.plotly_chart(fig)
        else:
            st.write("Selected data not available for histogram.")

        st.markdown("---")
    else:
        st.write("Processed data not found or empty.")

#------------Box Plot 



def box_plot_all_data(imputed_crypto_stock_data):
    """
    Displays a monthly box plot for a selected cryptocurrency and metric,
    showing the distribution of values per month.
    """
    if imputed_crypto_stock_data is not None and not imputed_crypto_stock_data.empty:
        # Extract list of cryptocurrencies
        cryptos = sorted(set(col.split(' ')[0] for col in imputed_crypto_stock_data.columns))
        metrics = ['Open', 'Close']

        # User select cryptocurrency
        crypto_choice = st.selectbox("Select cryptocurrency", cryptos, key='month_box_crypto')

        # User select metric
        metric_choice = st.selectbox("Select metric", metrics, key='month_box_metric')

        # Construct column name
        selected_col = f"{crypto_choice} {metric_choice}"

        if selected_col in imputed_crypto_stock_data.columns:
            df_time = imputed_crypto_stock_data.reset_index()
            df_time['Date'] = pd.to_datetime(df_time['Date'])
            # Add Year and Month columns for grouping
            df_time['YearMonth'] = df_time['Date'].dt.to_period('M').astype(str)

            # Create box plot grouped by YearMonth
            fig = px.box(
                df_time,
                x='YearMonth',
                y=selected_col,
                points='all'  # Show all points for better insight
            )

            fig.update_layout(
                xaxis_title='Month',
                yaxis_title=f"{crypto_choice} {metric_choice}",
                title=f"{crypto_choice} {metric_choice} Distribution by Month"
            )

            st.plotly_chart(fig)
        else:
            st.write("Selected data not available for plotting.")

        st.markdown("---")
    else:
        st.write("Processed data not found or empty.")


#---- Correlation matrix 


def correlation_matrix_all_data(imputed_crypto_stock_data):
    """
    Displays a correlation matrix heatmap for either the 'Open' or 'Close' metrics across all cryptocurrencies.
    """
    if imputed_crypto_stock_data is not None and not imputed_crypto_stock_data.empty:
        metrics = ['Open', 'Close']
        metric_choice = st.selectbox("Select metric for correlation matrix", metrics, key='corr_metric')

        # Filter columns for the selected metric
        relevant_cols = [col for col in imputed_crypto_stock_data.columns if col.endswith(f" {metric_choice}")]
        if relevant_cols:
            data_for_corr = imputed_crypto_stock_data[relevant_cols]
            # Compute correlation matrix
            corr = data_for_corr.corr()

            # Plot heatmap
            fig = px.imshow(
                corr,
                text_auto=True,
                aspect='auto',
                color_continuous_scale='Viridis',
                title=f'Correlation Matrix ({metric_choice})'
            )

            st.plotly_chart(fig)
            st.markdown("---")
        else:
            st.write(f"No columns found for metric '{metric_choice}'.")
    else:
        st.write("Processed data not found or empty.")

