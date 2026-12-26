
import pandas as pd

print("AquaSentinel - Machine Learning Started!")

# STEP 1: LOAD DATASET

df = pd.read_csv("sample_data/lakes.csv")

print("\nDataset Loaded Successfully!")

# STEP 2: CLEAN COLUMN NAMES

df.columns = df.columns.str.strip().str.lower()

print("\n--- DATASET COLUMNS ---")
print(df.columns.tolist())

# STEP 3: DATASET PREVIEW

print("\n--- DATASET PREVIEW ---")
print(df.head())

# STEP 4: DATASET INFORMATION

print("\n--- DATASET INFORMATION ---")
print(df.info())

# STEP 5: DATASET SIZE

print("\nTotal Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# STEP 6: MISSING VALUES

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# STEP 7: DUPLICATE RECORDS

print("\nDuplicate Records:", df.duplicated().sum())

# STEP 8: NUMERICAL COLUMNS

print("\n--- NUMERICAL COLUMNS ---")
print(df.select_dtypes(include="number").columns.tolist())

# STEP 9: CATEGORICAL COLUMNS

print("\n--- CATEGORICAL COLUMNS ---")
print(df.select_dtypes(include="object").columns.tolist())

# STEP 10: WATER QUALITY DATA

print("\n--- WATER QUALITY DATA ---")

if "density_cells_per_ml" in df.columns:
    print(df["density_cells_per_ml"].describe())

if "severity" in df.columns:
    print("\nSeverity Categories:")
    print(df["severity"].value_counts(dropna=False))

# STEP 11: DATA CLEANING

clean_df = df.drop_duplicates().copy()

print("\n--- CLEAN DATASET ---")
print("Original Rows:", len(df))
print("Clean Rows:", len(clean_df))

# STEP 12: NUMERICAL DATA PREPARATION

numeric_data = clean_df.select_dtypes(include="number")

print("\n--- PREPARED NUMERICAL DATA ---")
print(numeric_data.head())

print("\nPrepared Dataset Shape:", numeric_data.shape)

print("\nAquaSentinel Data Analysis Completed!")
# STEP 13: SEVERITY ANALYSIS

print("\n--- SEVERITY ANALYSIS ---")

if "severity" in clean_df.columns:
    print(clean_df["severity"].value_counts())
else:
    print("Severity column not found!")
    # STEP 14: FEATURES AND TARGET

print("\n--- ML FEATURES AND TARGET ---")

features = ["latitude", "longitude", "density_cells_per_ml"]
target = "severity"

X = clean_df[features]
y = clean_df[target]

print("\nInput Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)
# STEP 15: MACHINE LEARNING MODEL

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

print("\n--- MODEL TRAINING ---")

model = DecisionTreeClassifier(random_state=42)

model.fit(X, y)

predictions = model.predict(X)

accuracy = accuracy_score(y, predictions)

print("\nModel Training Completed!")
print("Predictions:", predictions)
print("Training Accuracy:", accuracy)
# STEP 16: SAVE TRAINED MODEL

import joblib

joblib.dump(model, "water_quality_model.pkl")

print("\nModel Saved Successfully!")
print("File: water_quality_model.pkl")