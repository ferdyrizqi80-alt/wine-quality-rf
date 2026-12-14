import os
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv("winequality-red.csv", sep=None, engine="python")
if df.shape[1] == 1:
    df = pd.read_csv("winequality-red.csv", sep=";")

X = df.drop(columns=["quality"])
y = df["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

with open("RF_wine_pickle", "wb") as f:
    pickle.dump(model, f)

print("Berhasil disimpan ke:", os.path.abspath("RF_wine_pickle"))
print("Akurasi data uji:", round(model.score(X_test, y_test), 4))
