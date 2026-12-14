import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("diabetes.csv")

print(data.head())

X = data.drop("Outcome", axis=1)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(X_scaled)

data["Cluster"] = kmeans.labels_

print("\nCluster Centers:")
print(kmeans.cluster_centers_)

print("\nNumber of records in each cluster:")
print(data["Cluster"].value_counts())

print("\nDataset with Cluster Labels:")
print(data.head())

# Visualizing using the first two features
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans.labels_)
plt.xlabel("Pregnancies (Scaled)")
plt.ylabel("Glucose (Scaled)")
plt.title("K-Means Clustering on Diabetes Dataset")
plt.show()
