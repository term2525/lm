# Assignment 12 - The data set refers to clients of a wholesale distributor. It includes the annual  spending in monetary units on diverse product categories. Using data Wholesale  customer dataset compute agglomerative clustering to find out annual spending  clients in the same region.
# Source: https://nilambari-machinelearning.blogspot.com/2024/10/assignment-12-data-set-refers-to.html

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage

# Step 1: Load the data
df = pd.read_csv('customers.csv')

# Display the first few rows of the data
print("First few rows of the dataset:")
print(df.head())

# Step 2: Data Preprocessing
# Check for missing values
print("\nChecking for missing values:")
print(df.isnull().sum())

# Standardize the numerical features for better clustering performance
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df.iloc[:, 2:])  # Only scale the spending data (excluding region and channel)

# Step 3: Perform Agglomerative Clustering
# Define the model and set the number of clusters (you can adjust n_clusters)
n_clusters = 3
agg_clustering = AgglomerativeClustering(n_clusters=n_clusters)
df['Cluster'] = agg_clustering.fit_predict(df_scaled)

# Step 4: Analyze Clusters
print("\nClustered Data:")
print(df[['Region', 'Cluster']].head())

# Group the data by clusters and regions to see the distribution of clients
print("\nCluster distribution by Region:")
print(df.groupby(['Region', 'Cluster']).size())

# Step 5: Visualize the dendrogram (optional but useful to understand clustering)
plt.figure(figsize=(10, 7))
dendrogram(linkage(df_scaled, method='ward'))
plt.title('Dendrogram for Agglomerative Clustering')
plt.xlabel('Clients')
plt.ylabel('Euclidean distances')
plt.show()

# Step 6: Visualize the clusters in 2D space using PCA (optional)
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
pca_result = pca.fit_transform(df_scaled)
df['PCA1'] = pca_result[:, 0]
df['PCA2'] = pca_result[:, 1]

# Plot the clusters based on PCA components
plt.figure(figsize=(8, 6))
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=df, palette='Set1', s=100)
plt.title('Clusters of Clients based on Annual Spending (Agglomerative Clustering)')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.legend(title='Cluster')
plt.show()