import pandas as pd
import os

# Create raw directory if it doesn't exist
os.makedirs('data/raw', exist_ok=True)

print("📥 Downloading heart disease dataset...")

# Dataset URL from UCI Machine Learning Repository
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

# Column names for the dataset
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# Load the data
df = pd.read_csv(url, names=columns, na_values='?')

# Save to CSV
df.to_csv('data/raw/heart_disease.csv', index=False)

print(f"✅ Dataset downloaded successfully!")
print(f"   📊 Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(f"   💾 Saved to: data/raw/heart_disease.csv")
print(f"\n📋 First 3 rows:")
print(df.head(3)) 