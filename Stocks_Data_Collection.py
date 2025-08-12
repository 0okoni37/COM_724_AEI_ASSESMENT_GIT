import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

# List of stock/financial symbols
selected_stock_symbols = [
    'AAPL-USD','GOOGL-USD','MSFT-USD','AMZN-USD','META-USD',
    'TSLA-USD','BCS-USD','HSBC-USD'
]

# Date range: last year
end_date = datetime.today()
start_date = end_date - timedelta(days=366)

# Download data for the selected symbols
try:
    print("Downloading data for selected stock/indices...")
    stock_data = yf.download(
        selected_stock_symbols,
        start=start_date.strftime('%Y-%m-%d'),
        end=end_date.strftime('%Y-%m-%d'),
        interval='1d',
        group_by='ticker',
        auto_adjust=True,
        rounding=True
    )
except Exception as e:
    print(f"Error during download: {e}")
    stock_data = pd.DataFrame()

# Mapping of ticker symbols to full names (update as needed)
full_name_map = {
    'AAPL-USD': 'Apple',
    'GOOGL-USD': 'Alphabet',
    'MSFT-USD': 'Microsoft',
    'AMZN-USD': 'Amazon',
    'META-USD': 'Meta',
    'TSLA-USD': 'Tesla',
    'BCS-USD': 'Barclays',  
    'HSBC-USD': 'HSBC'
}

# Process data if downloaded successfully
if not stock_data.empty:
    # Prepare list to collect per-symbol DataFrames
    all_stock_data = []

    # Handle MultiIndex columns if present
    if isinstance(stock_data.columns, pd.MultiIndex):
        # Extract symbol levels
        symbols_in_data = stock_data.columns.levels[0]
        for symbol in symbols_in_data:
            df_symbol = stock_data[symbol].copy()
            # Append symbol as a column
            df_symbol['Symbol'] = symbol
            all_stock_data.append(df_symbol)
        combined_df = pd.concat(all_stock_data)
        # Replace 'Symbol' with full name
        combined_df['SymbolFull'] = combined_df['Symbol'].map(full_name_map).fillna(combined_df['Symbol'])
    else:
        # Single symbol data
        combined_df = stock_data.copy()
        combined_df['Symbol'] = selected_stock_symbols[0]  # assign the first symbol

    # Replace symbol with full name if mapping exists
    if 'Symbol' in combined_df.columns:
        combined_df['SymbolFull'] = combined_df['Symbol'].map(full_name_map).fillna(combined_df['Symbol'])
    elif 'SymbolFull' not in combined_df.columns:
        # For single symbol data
        combined_df['SymbolFull'] = combined_df.get('Symbol', selected_stock_symbols[0])

    # For clarity, replace 'Symbol' with full name
    combined_df['Symbol'] = combined_df['SymbolFull']
    combined_df.drop(columns='SymbolFull', inplace=True)

    # Now, pivot data: rows by 'Date', columns for each metric and symbol
    processed_stock_data = combined_df.pivot_table(
        index='Date',
        columns='Symbol',
        values=['Open', 'High', 'Low', 'Close', 'Volume']
    )

    # Reset index to have 'Date' as column
    processed_stock_data = processed_stock_data.reset_index()

    # Flatten MultiIndex columns
    processed_stock_data.columns = [
        f"{col[1]}_{col[0]}" if col[1] != '' else col[0] for col in processed_stock_data.columns
    ]

    # Replace '-' with '_' in column names
    processed_stock_data.columns = processed_stock_data.columns.str.replace('-', '_')
    processed_stock_data.columns = processed_stock_data.columns.str.replace('_', ' ')

    # Final step: reorder columns, keep 'Date' first
    excluded_column = 'Date'

    # Get all columns except 'Date'
    columns_except_date = [col for col in processed_stock_data.columns if col != excluded_column]

    # Sort columns alphabetically
    sorted_columns = sorted(columns_except_date)

    # Reorder columns
    new_column_order = [excluded_column] + sorted_columns

    # Select columns
    raw_stock_data = processed_stock_data[new_column_order]

    # Save to CSV
    raw_stock_data.to_csv('raw_stock_data.csv', index=False)
    print("Data saved to 'raw_stock_data.csv'.")

else:
    print("No data retrieved.")
raw_stock_data = raw_stock_data.sort_values(by='Date')