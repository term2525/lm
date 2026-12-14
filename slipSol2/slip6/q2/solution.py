# Assignment 11 - Use K-means clustering model and classify the employees into various income groups  or clusters. Preprocess data if require (i.e. drop missing or null values). Use elbow  method and Silhouette Score to find value of k.
# Source: https://nilambari-machinelearning.blogspot.com/2024/10/assignment-11-use-k-means-clustering.html

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('Employee.csv')

# Display the first few rows of the dataset to understand its structure
print("First few rows of the dataset:")
print(df.head())

print("\nChecking for missing values:")
print(df.isnull().sum())

df = df.dropna(subset=['PaymentTier'])

scaler = StandardScaler()
df['PaymentTier'] = scaler.fit_transform(df[['PaymentTier']])

inertia = []
K = range(1, 11)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(df[['PaymentTier']])
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K, inertia, 'bx-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.show()

silhouette_scores = []
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(df[['PaymentTier']])
    score = silhouette_score(df[['PaymentTier']], labels)
    silhouette_scores.append(score)
    print(f"For k={k}, Silhouette Score = {score}")

plt.figure(figsize=(8, 5))
plt.plot(range(2, 11), silhouette_scores, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Scores for Different k Values')
plt.show()

optimal_k = 3

kmeans = KMeans(n_clusters=optimal_k, random_state=42)
df['Cluster'] = kmeans.fit_predict(df[['PaymentTier']])

df['Income_Group'] = df['Cluster'].map({
    0: 'Low Income',
    1: 'Medium Income',
    2: 'High Income'
})

print("\nClustered data with Income Groups:")
print(df[['Age', 'Cluster', 'ExperienceInCurrentDomain']].head())

plt.figure(figsize=(8, 5))
for cluster in range(optimal_k):
    cluster_data = df[df['Cluster'] == cluster]
    plt.scatter(cluster_data['PaymentTier'], [cluster] * len(cluster_data), label=f'Cluster {cluster}')

plt.xlabel('Scaled Income')
plt.ylabel('Cluster')
plt.title('Income Clusters')
plt.legend()
plt.show()