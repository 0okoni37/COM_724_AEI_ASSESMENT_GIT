
import pandas as pd
import streamlit as st
import pandas as pd
import plotly.express as px
from Crypto_Data_Collection import raw_crypto_data 
from Stocks_Data_Collection import  raw_stock_data
from Data_Understanding import imputed_crypto_stock_data,imputed_raw_crypto_data,imputed_raw_stock_data
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

## Select only the close price from the data frame-----------

crypto_close_columns = [col for col in imputed_raw_crypto_data.columns if 'Close' in col]
crypto_selected_columns = ['Date'] + crypto_close_columns
crypto_data_for_pivot = imputed_raw_crypto_data[crypto_selected_columns]

# Remove the word close from the columns
crypto_data_for_pivot = crypto_data_for_pivot.copy()
crypto_data_for_pivot.rename(columns=lambda x: x.replace(' Close', ''), inplace=True)
crypto_data_for_pivot.to_csv('crypto_data_for_pivot.csv',index=False)

#----------- Pivot data-----------------------------------------

# Create DataFrame
pivot_crypto_data = pd.DataFrame(crypto_data_for_pivot)

# Set 'Date' as index
pivot_crypto_data.set_index('Date', inplace=True)

# Transpose
pivot_crypto_data = pivot_crypto_data.T

# Add a numbered index and move metrics as a column
pivot_crypto_data.reset_index(inplace=True)
pivot_crypto_data.index.name = None
pivot_crypto_data.index += 0  # Start index from 1
pivot_crypto_data.rename(columns={'index': 'Crypto_Coin'}, inplace=True)
pivot_crypto_data

#------------------PCA ----------------------------------------------

# Step 1: Create a sample dataset
pivot_crypto_data = pd.DataFrame(pivot_crypto_data)
# Step 2: Separate features from CustomerID
features = pivot_crypto_data.drop('Crypto_Coin', axis=1)
# Step 3: Standardize the features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)
# Step 4: Perform PCA
pca = PCA()
pca_result = pca.fit_transform(features_scaled)
# Step 5: Calculate explained variance ratio
explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance_ratio = np.cumsum(explained_variance_ratio)
# Step 7: Print explained variance ratio
print("Explained variance ratio:")
for i, ratio in enumerate(explained_variance_ratio):
    print(f"PC{i+1}: {ratio:.4f}")
# Step 8: Choose number of components (e.g., 4) and transform data
n_components = 10
pca_final = PCA(n_components=n_components)
pca_result_final = pca_final.fit_transform(features_scaled)
# Step 9: Create a new dataframe with PCA results
pca_df = pd.DataFrame(
    data=pca_result_final,
    columns=[f'PC{i+1}' for i in range(n_components)]
)
pca_df['Crypto_Coin'] = pivot_crypto_data['Crypto_Coin']
Neworder=['Crypto_Coin','PC1','PC2','PC3','PC4','PC5','PC6','PC7','PC8','PC9','PC10']
pca_df = pca_df.reindex(columns=Neworder)
# Display the first few rows of the PCA result
print("\nFirst few rows of PCA result:")
pca_to_show=pca_df.head()
pca_to_show.set_index('Crypto_Coin',inplace=True)


#-----------------------------K-Means Clustering ------------------------------------

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans

cluster_data = pd.DataFrame(pca_df)

# Step 2: Separate features from Crypto_Coin
cluster_features = cluster_data.drop('Crypto_Coin', axis=1)

# Perform KMeans clustering with 4 clusters
kmeans = KMeans(n_clusters=4, random_state=42)
cluster_features['Cluster'] = kmeans.fit_predict(cluster_features)
cluster_features['Crypto_Coin']=cluster_data['Crypto_Coin'].values

Neworder=['Crypto_Coin','Cluster','PC1','PC2','PC3','PC4','PC5','PC6','PC7','PC8','PC9','PC10']
cluster_features = cluster_features.reindex(columns=Neworder)

for cluster_label, group in cluster_features.groupby('Cluster'):
    print(f"\nCrypto_Coins in Cluster {cluster_label}:")
    print(group['Crypto_Coin'].values)



import pandas as pd

# Initialize a list to store the results
cluster_summary = []

# Group by 'Cluster' and gather 'Crypto_Coin' for each group
for cluster_label, group in cluster_features.groupby('Cluster'):
    # Convert list to a comma-separated string
    coins_str = ', '.join(group['Crypto_Coin'])
    cluster_summary.append({
        'Cluster': cluster_label,
        'Crypto_Coins': coins_str
    })

# Convert the list of dictionaries to a DataFrame
cluster_df = pd.DataFrame(cluster_summary)

#cluster_df =cluster_df.reset_index(drop=True)



# Convert DataFrame to HTML with custom CSS for word wrapping
html_table = cluster_df.to_html(index=False)


# Apply CSS to wrap text in 'Crypto_Coins' column
styled_html = f"""
<style>
table {{
    width: 100%;
    border-collapse: collapse;
}}
th, td {{
    border: 1px solid black;
    padding: 8px;
    text-align: center;
    word-wrap: break-word;
}}

</style>
{html_table}
"""
