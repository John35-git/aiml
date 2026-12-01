
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Read dataset
data = pd.read_csv(r"Mall_Customers.csv")
print(data.head())

# Select Annual Income and Spending Score
X = data.iloc[:, [3, 4]]

# Create linkage matrix
linked = linkage(X, method='ward')

# Plot dendrogram
plt.figure(figsize=(10, 6))
dendrogram(linked)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Distance")
plt.grid()
plt.show()

# Apply Agglomerative Clustering
labels = AgglomerativeClustering(
    n_clusters=5, linkage='ward'
).fit_predict(X)

# Display cluster labels
print("\nCluster Labels:\n", labels)

# Add cluster numbers
data['Cluster'] = labels + 1

print("\nCustomers with Cluster:\n",
      data[['CustomerID', 'Annual Income (k$)',
            'Spending Score (1-100)', 'Cluster']].head(20))

# Plot clusters
plt.figure(figsize=(8, 6))
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=labels, s=100)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Hierarchical Clustering of Mall Customers")
plt.grid()
plt.show()
