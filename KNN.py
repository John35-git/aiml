
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Input data
x1 = np.array([3,1,1,2,1,6,6,6,5,6,7,8,9,8,9,9,8])
x2 = np.array([5,4,6,6,5,8,6,7,6,7,1,2,1,2,3,2,3])

# Combine two features
X = np.column_stack((x1, x2))

# Create K-Means model
model = KMeans(n_clusters=3, random_state=42, n_init=10)

# Perform clustering
labels = model.fit_predict(X)

# Display results
print("Cluster Labels:\n", labels)

print("\nCluster Centroids:\n", model.cluster_centers_)

# Plot clusters
for i in range(3):
    plt.scatter(X[labels==i,0], X[labels==i,1],
                label=f"Cluster {i+1}")

# Plot centroids
plt.scatter(model.cluster_centers_[:,0],
            model.cluster_centers_[:,1],
            color="red", marker="X", s=200,
            label="Centroids")

plt.title("K-Means Clustering")
plt.xlabel("X1")
plt.ylabel("X2")
plt.xlim(0,10)
plt.ylim(0,10)
plt.grid()
plt.legend()
plt.show()