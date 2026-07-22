import pandas as pd
import numpy as np
import joblib
import sys
import os

# Add src to Python path so we can import preprocessor
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# IMPORTANT: Import the preprocessor class BEFORE loading the saved one
from src.preprocessor import HeartDiseasePreprocessor

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("🤖 TRAINING HEART DISEASE MODEL")
print("="*50)

# 1. Load data
df = pd.read_csv('data/raw/heart_disease.csv')
print(f"1. 📊 Loaded data: {df.shape[0]} samples")

# 2. Try to load preprocessor, if fails create new one
try:
    # We need to import the class first, then load
    preprocessor = joblib.load('models/preprocessor.joblib')
    print("2. ✅ Loaded existing preprocessor")
except Exception as e:
    print(f"2. ⚠️ Could not load preprocessor: {e}")
    print("   Creating new preprocessor...")
    preprocessor = HeartDiseasePreprocessor()
    print("   ✅ Created new preprocessor")

# 3. Prepare features
X, y = preprocessor.prepare_features(df, is_training=True)
print(f"3. 🛠️ Prepared features: X={X.shape}, y={y.shape}")

# 4. Save preprocessor (in case it was newly created)
os.makedirs('models', exist_ok=True)
joblib.dump(preprocessor, 'models/preprocessor.joblib')
print("4. 💾 Preprocessor saved/updated")

# 5. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"5. ✂️ Split data: Train={X_train.shape}, Test={X_test.shape}")

# 6. Train model
print("6. 🌲 Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("   ✅ Model trained!")

# 7. Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"7. 📈 Model accuracy: {accuracy:.3f}")

# 8. Save model
joblib.dump(model, 'models/heart_model.joblib')
print(f"8. 💾 Model saved to: models/heart_model.joblib")

# 9. Show detailed results
print("\n" + "="*50)
print("📊 DETAILED RESULTS")
print("="*50)
print(f"Test set size: {len(y_test)} samples")
print(f"Accuracy: {accuracy:.2%}")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, 
                          target_names=['No Disease', 'Disease']))

print("\n🎉 TRAINING COMPLETE!") 