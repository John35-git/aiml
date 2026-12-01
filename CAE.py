#import libraries
import numpy as np
import pandas as pd

# Read dataset
data = pd.read_csv(r'trainingdata.csv')
print(data)

# Separate attributes and target
X = np.array(data.iloc[:, :-1])
y = np.array(data.iloc[:, -1])

def learn(X, y):

    # Initialize Specific and General boundaries
    S = X[0].copy()
    G = [['?' for _ in S] for _ in S]

    for i, h in enumerate(X):

        print("\nInstance", i+1, ":", h)

        if y[i].lower() == "yes":

            # Process positive example
            for j in range(len(S)):
                if S[j] != h[j]:
                    S[j] = '?'
                    G[j][j] = '?'

        else:

            # Process negative example
            for j in range(len(S)):
                G[j][j] = S[j] if S[j] != h[j] else '?'

        print("Specific hypothesis:", S)
        print("General hypothesis:", G)

    # Remove completely general rows
    G = [g for g in G if g != ['?'] * len(S)]

    return S, G


S, G = learn(X, y)

print("\nFinal Specific Hypothesis:", S)
print("Final General Hypothesis:", G)
