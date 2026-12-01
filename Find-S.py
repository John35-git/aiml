
import pandas as pd
import numpy as np

# Read dataset
data = pd.read_csv(r"trainingdata.csv")
print(data)

# Separate attributes and target
X = np.array(data.iloc[:, :-1])
y = np.array(data.iloc[:, -1])

print("Attributes:", X)
print("Target:", y)

# Find-S Algorithm
h = None

for i in range(len(y)):
    if y[i].lower() == "yes":

        if h is None:
            h = X[i].copy()

        else:
            for j in range(len(h)):
                if h[j] != X[i][j]:
                    h[j] = '?'

print("Final Hypothesis:", h)