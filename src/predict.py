import pandas as pd
import numpy as np
import joblib
import sys
import os

# Add src to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# IMPORTANT: Import the class first
from src.preprocessor import HeartDiseasePreprocessor

def predict_heart_disease(patient_data):
    """
    Predict heart disease risk for a single patient
    
    Args:
        patient_data (dict): Dictionary with patient features
    
    Returns:
        dict: Prediction results
    """
    try:
        print(f"🔍 Processing patient data...")
        
        # 1. Load model and preprocessor (with proper imports)
        # First check if files exist
        if not os.path.exists('models/heart_model.joblib'):
            return {'error': 'Model not found. Please train the model first.', 'has_heart_disease': None, 'probability': None}
        
        if not os.path.exists('models/preprocessor.joblib'):
            return {'error': 'Preprocessor not found.', 'has_heart_disease': None, 'probability': None}
        
        # Load with proper class definition available
        model = joblib.load('models/heart_model.joblib')
        preprocessor = joblib.load('models/preprocessor.joblib')
        print("   ✅ Loaded model and preprocessor")
        
        # 2. Convert input to DataFrame
        patient_df = pd.DataFrame([patient_data])
        print(f"   ✅ Created DataFrame with columns: {list(patient_df.columns)}")
        
        # 3. Preprocess
        X_processed, _ = preprocessor.prepare_features(patient_df, is_training=False)
        print(f"   ✅ Preprocessed data shape: {X_processed.shape}")
        
        # 4. Make prediction
        prediction = model.predict(X_processed)[0]
        probability = model.predict_proba(X_processed)[0][prediction]
        print(f"   ✅ Prediction: {prediction}, Probability: {probability:.2f}")
        
        # 5. Format results
        result = {
            'has_heart_disease': bool(prediction),
            'probability': float(probability),
            'risk_level': 'High' if prediction == 1 else 'Low',
            'message': '⚠️ High risk - consult doctor' if prediction == 1 
                      else '✅ Low risk - maintain healthy lifestyle'
        }
        
        return result
        
    except Exception as e:
        print(f"❌ Error in prediction: {str(e)}")
        return {
            'error': str(e),
            'has_heart_disease': None,
            'probability': None
        }

# Test function
if __name__ == "__main__":
    print("🔍 TESTING PREDICTION FUNCTION")
    print("="*50)
    
    # CORRECTED Sample patient data (NO extra quotes)
    test_patient = {
        'age': 52,
        'sex': 1,
        'cp': 2,
        'trestbps': 138,
        'chol': 223,
        'fbs': 0,
        'restecg': 0,
        'thalach': 169,
        'exang': 0,
        'oldpeak': 0.0,
        'slope': 2,
        'ca': 0,
        'thal': 3
    }
    
    print(f"🧑‍⚕️ Test patient: {test_patient}")
    print("\n🔮 Making prediction...")
    
    result = predict_heart_disease(test_patient)
    
    print("\n" + "="*50)
    print("📋 PREDICTION RESULT")
    print("="*50)
    
    if 'error' in result:
        print(f"❌ Error: {result['error']}")
    else:
        print(f"❤️ Heart Disease: {'YES' if result['has_heart_disease'] else 'NO'}")
        print(f"📊 Probability: {result['probability']:.1%}")
        print(f"⚠️ Risk Level: {result['risk_level']}")
        print(f"💡 Recommendation: {result['message']}")
    
    print("\n✅ Prediction test complete!") 