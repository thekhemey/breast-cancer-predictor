import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("data.csv")
df["diagnosis"] = df["diagnosis"].apply(lambda v: 1 if v == "M" else 0)
df.drop("id", axis=1, inplace=True)

# Remove highly correlated features
corr_matrix = df.drop("diagnosis", axis=1).corr().abs()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
tri_df = corr_matrix.mask(mask)
to_drop = [x for x in tri_df.columns if any(tri_df[x] > 0.92)]
df.drop(to_drop, axis=1, inplace=True)

features = [c for c in df.columns if c != "diagnosis"]
X = df[features]
y = df["diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)

model = SVC(C=15, gamma=0.01, probability=True)
model.fit(X_train_sc, y_train)

with open("bc_model.pkl", "wb") as f:
    pickle.dump({"model": model, "scaler": scaler, "features": features}, f)

print("Model saved!")
print("Features:", features)