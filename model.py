import pandas as pd

# Dataset Load
df = pd.read_csv("dataset/Crop_recommendation.csv")

# First 5 Rows
print("===== First 5 Rows =====")
print(df.head())

# Dataset Shape
print("\n===== Dataset Shape =====")
print(df.shape)

# Columns
print("\n===== Columns =====")
print(df.columns)

# Missing Values
print("\n===== Missing Values =====")
print(df.isnull().sum())

# Dataset Information
print("\n===== Dataset Info =====")
print(df.info())

# Crop Names
print("\n===== Crop Names =====")
print(df["label"].unique())

# Number of Crops
print("\n===== Total Crops =====")
print(df["label"].nunique())

# Features and Label
X = df.drop("label", axis=1)
y = df["label"]

print("\n===== Features (X) =====")
print(X.head())

print("\n===== Labels (y) =====")
print(y.head())

from sklearn.model_selection import train_test_split

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n===== Train Shape =====")
print(X_train.shape)

print("\n===== Test Shape =====")
print(X_test.shape)

from sklearn.ensemble import RandomForestClassifier

# Create Model
model = RandomForestClassifier(random_state=42)

# Train Model
model.fit(X_train, y_train)

print("✅ Model Trained Successfully!")

from sklearn.metrics import accuracy_score

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n===== Model Accuracy =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

import joblib

# Save Model
joblib.dump(model, "model/crop_model.pkl")

print("✅ Model Saved Successfully!")