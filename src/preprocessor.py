import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

class HeartDiseasePreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputation_values = {}
    
    def clean_data(self, df, is_training=True):
        """Clean and prepare the data"""
        df_clean = df.copy()
        
        # Only convert target if it exists (for training data)
        if 'target' in df_clean.columns:
            df_clean['target'] = df_clean['target'].apply(
                lambda x: 1 if x > 0 else 0
            )
        
        # Handle missing values
        for col in df_clean.columns:
            if df_clean[col].isnull().any():
                if col not in self.imputation_values:
                    self.imputation_values[col] = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(self.imputation_values[col])
        
        return df_clean
    
    def prepare_features(self, df, is_training=True):
        """Prepare features for modeling"""
        if is_training:
            # For training: Clean data and separate target
            df_clean = self.clean_data(df, is_training=True)
            X = df_clean.drop('target', axis=1)
            y = df_clean['target']
        else:
            # For prediction: Only clean data (no target column)
            df_clean = self.clean_data(df, is_training=False)
            X = df_clean
            y = None  # No target for prediction
        
        # Scale features
        if is_training:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, y

def main():
    print("🧪 Testing HeartDiseasePreprocessor...")
    
    # Load data
    df = pd.read_csv('data/raw/heart_disease.csv')
    
    # Create preprocessor
    preprocessor = HeartDiseasePreprocessor()
    
    # Process data for training
    X, y = preprocessor.prepare_features(df, is_training=True)
    
    print(f"✅ Success! Processed data:")
    print(f"   📐 X shape: {X.shape}")
    print(f"   📐 y shape: {y.shape}")
    print(f"   📊 Classes: {np.bincount(y)} (0=No Disease, 1=Disease)")
    
    # Test prediction mode
    print("\n🧪 Testing prediction mode...")
    test_df = df.drop('target', axis=1).iloc[:1]  # One sample without target
    X_pred, _ = preprocessor.prepare_features(test_df, is_training=False)
    print(f"   ✅ Prediction data shape: {X_pred.shape}")
    
    # Save preprocessor
    os.makedirs('models', exist_ok=True)
    joblib.dump(preprocessor, 'models/preprocessor.joblib')
    print("   💾 Preprocessor saved to: models/preprocessor.joblib")

if __name__ == "__main__":
    main() 