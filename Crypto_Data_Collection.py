import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

# List of cryptocurrency symbols
# Your list of tickers
selected_crypto_symbols = [
    'PUNK-USD', 'BTC-USD', 'BTCB-USD', 'FBTC-USD', 'UNIBTC-USD', 'ALLBTC-USD', 'PAXG-USD',
    'XAUT-USD', 'LSETH-USD', 'WBETH-USD', 'WETH-USD', 'ETH-USD', 'PANDORA-USD', 'BNB-USD',
    'BCH-USD', 'AAVE-USD', 'SOL-USD', 'LTC-USD', 'ZEC-USD', 'DASH-USD', 'AVAX-USD', 'ETC-USD',
    'LINK-USD', 'NEO-USD', 'ATOM-USD', 'DOT-USD', 'FIL-USD', 'XRP-USD', 'FTT-USD', 'THETA-USD'
]


# Date range: last year
end_date = datetime.today()
start_date = end_date - timedelta(days=365)

# Download data for the selected symbols
try:
    print("Downloading data for selected cryptocurrencies...")
    crypto_data = yf.download(
        selected_crypto_symbols,
        start=start_date.strftime('%Y-%m-%d'),
        end=end_date.strftime('%Y-%m-%d'),
        interval='1d',
        group_by='ticker',
        auto_adjust=True,
        rounding=True
    )
except Exception as e:
    print(f"Error during download: {e}")
    crypto_data = pd.DataFrame()

# Mapping of ticker symbols to full names
full_name_map = {
    'PUNK-USD': 'Punk Vault','BTC-USD': 'Bitcoin','BTCB-USD': 'Bitcoin BEP2','FBTC-USD': 'Function',  
    'UNIBTC-USD': 'Universal BTC','ALLBTC-USD': 'Osmosis allBTC','PAXG-USD': 'PAX Gold','XAUT-USD': 'Tether Gold',
    'LSETH-USD': 'Liquid Staked ETH','WBETH-USD': 'Wrapped Beacon','WETH-USD': 'WETH','ETH-USD': 'Ethereum',
    'PANDORA-USD': 'Pandora', 'BNB-USD': 'BNB','BCH-USD': 'Bitcoin Cash','AAVE-USD': 'Aave','SOL-USD': 'Solana',
    'LTC-USD': 'Litecoin','ZEC-USD': 'Zcash','DASH-USD': 'Dash','AVAX-USD': 'Avalanche','ETC-USD': 'Ethereum Classic',
    'LINK-USD': 'Chainlink','NEO-USD': 'Neo','ATOM-USD': 'Cosmos','DOT-USD': 'Polkadot','FIL-USD': 'Filecoin',
    'XRP-USD': 'XRP','FTT-USD': 'FTX Token','THETA-USD': 'Theta Network'

}

# Rename columns based on symbol to full name mapping
if not crypto_data.empty:
    # Depending on how the data is structured, the columns may have MultiIndex
    # Flatten columns to level 1 if MultiIndex
    if isinstance(crypto_data.columns, pd.MultiIndex):
        # Rename only the first level which contains the symbols
        new_columns = []
        for col in crypto_data.columns:
            symbol = col[0]
            metric = col[1]
            full_name = full_name_map.get(symbol, symbol)
            new_columns.append((full_name, metric))
        crypto_data.columns = pd.MultiIndex.from_tuples(new_columns)
    else:
        # Single-level columns, e.g., when only one symbol
        new_columns = []
        for col in crypto_data.columns:
            full_name = full_name_map.get(col, col)
            new_columns.append(full_name)
        crypto_data.columns = new_columns

    # Now organize data for analysis
    all_crypto_data = []

    # If MultiIndex columns, process accordingly
    if isinstance(crypto_data.columns, pd.MultiIndex):
        symbols = crypto_data.columns.levels[0]
        metrics = crypto_data.columns.levels[1]
        for symbol in symbols:
            df_symbol = crypto_data[symbol].copy()
            df_symbol['Symbol'] = symbol
            all_crypto_data.append(df_symbol)
    else:
        # Single symbol data
        df_symbol = crypto_data.copy()
        df_symbol['Symbol'] = 'Unknown'
        all_crypto_data.append(df_symbol)

    combined_df = pd.concat(all_crypto_data)
    # Pivot data for easy analysis
    processed_crypto_data = combined_df.pivot_table(
        index='Date',
        columns='Symbol',
        values=['Open', 'High', 'Low', 'Close', 'Volume']
    )
    
    # Reset index to keep 'Date' as a column
    processed_crypto_data = processed_crypto_data.reset_index()

    # Flatten MultiIndex columns
    processed_crypto_data.columns = [f"{col[1]}_{col[0]}" for col in processed_crypto_data.columns]
    
    # Now 'processed_crypto_data' has 'Date' as a regular column
else:
    print("No data retrieved.")


processed_crypto_data.columns = processed_crypto_data.columns.str.replace('-', '_')
processed_crypto_data.rename(columns={'_Date': 'Date'}, inplace=True)
processed_crypto_data.columns = processed_crypto_data.columns.str.replace('_', ' ')
excluded_column = 'Date'

# Get all columns except 'date'
columns_except_date = [col for col in processed_crypto_data.columns if col != excluded_column]

# Sort the remaining columns
sorted_columns = sorted(columns_except_date)

# Combine 'date' column with the sorted columns
new_column_order = [excluded_column] + sorted_columns

# Reorder the DataFrame columns
raw_crypto_data = processed_crypto_data[new_column_order]

#processed_crypto_data.to_csv('processed_crypto_data.csv',index=False)
raw_crypto_data.to_csv('raw_crypto_data.csv',index=False)

raw_crypto_data = raw_crypto_data.sort_values(by='Date')