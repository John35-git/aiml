import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import *

# Load Iris dataset
iris = load_iris()

X, y = iris.data, iris.target

# Create DataFrame
df = pd.DataFrame(X, columns=iris.feature_names)
df["species"] = iris.target_names[y]

print("Iris Dataset\nSamples:", len(X), "\nFeatures:", X.shape[1])
print("Feature names:", iris.feature_names)
print("Class names:", iris.target_names)

print("\nFirst 10 rows:\n", df.head(10))

# Save dataset
df.to_csv("iris_dataset.csv", index=False)

# Split dataset
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=10
)

# Create KNN model
model = KNeighborsClassifier(n_neighbors=3)

# Train model
model.fit(Xtr, ytr)

# Predict output
pred = model.predict(Xte)

# Display results
print("\nTraining data:", Xtr.shape)
print("Testing data:", Xte.shape)
print("Value of K: 3")

print("\nActual values:\n", yte)
print("\nPredicted values:\n", pred)

# Evaluate model
print("\nAccuracy:", accuracy_score(yte, pred))
print("\nAccuracy percentage:", accuracy_score(yte, pred)*100, "%")

print("\nConfusion Matrix:\n", confusion_matrix(yte, pred))

print("\nClassification Report:\n",
      classification_report(yte, pred, target_names=iris.target_names))

# Plot confusion matrix
cm = confusion_matrix(yte, pred)
