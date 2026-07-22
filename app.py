import streamlit as st
import pandas as pd
from src.predict import predict_heart_disease

# Page configuration
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-title {
        color: #e63946;
        text-align: center;
        font-size: 2.8rem;
        margin-bottom: 1rem;
    }
    .subtitle {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 25px;
        border-radius: 15px;
        margin: 25px 0;
        text-align: center;
        font-size: 1.2rem;
    }
    .low-risk {
        background-color: #d4edda;
        border: 3px solid #28a745;
        color: #155724;
    }
    .high-risk {
        background-color: #f8d7da;
        border: 3px solid #dc3545;
        color: #721c24;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #e63946, #ff6b6b);
        color: white;
        font-size: 1.2rem;
        height: 3rem;
        border-radius: 10px;
    }
    .info-box {
        background-color: #e8f4fd;
        border-left: 5px solid #2196F3;
        padding: 15px;
        margin: 10px 0;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-title">❤️ Heart Disease Risk Assessment</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Machine Learning Powered Heart Disease Prediction Tool</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3063/3063812.png", width=120)
    st.markdown("### 📋 About This Tool")
    st.info("""
    This tool uses a Random Forest model trained on the UCI Heart Disease Dataset.
    
    **Accuracy:** 90%
    **Samples:** 303 patients
    **Features:** 13 clinical parameters
    
    ⚠️ **For educational purposes only.**
    Consult healthcare professionals for medical advice.
    """)

# Main form
st.markdown("### 📝 Patient Information")

# Create two columns for inputs
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Demographics & Symptoms")
    age = st.slider("**Age**", 20, 100, 50)
    sex = st.radio("**Sex**", ["Female", "Male"])
    
    # ENHANCED: More descriptive chest pain types with icons
    cp = st.selectbox("**Chest Pain Type**", 
                     ["😟 Typical Angina (CP=0)", 
                      "😖 Atypical Angina (CP=1)", 
                      "😐 Non-anginal Pain (CP=2)", 
                      "😌 Asymptomatic (CP=3)"],
                     help="""Typical Angina: Chest pain related to decreased blood supply to the heart
Atypical Angina: Chest pain not meeting typical angina criteria
Non-anginal Pain: Chest pain not related to heart
Asymptomatic: No chest pain symptoms""")
    
    trestbps = st.slider("**Resting Blood Pressure (mm Hg)**", 90, 200, 120)
    chol = st.slider("**Cholesterol (mg/dl)**", 100, 400, 200)
    fbs = st.radio("**Fasting Blood Sugar > 120 mg/dl**", ["No", "Yes"])

with col2:
    st.markdown("#### Test Results")
    restecg = st.selectbox("**Resting ECG**", 
                          ["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"])
    thalach = st.slider("**Maximum Heart Rate**", 60, 220, 150)
    exang = st.radio("**Exercise Induced Angina**", ["No", "Yes"])
    oldpeak = st.slider("**ST Depression**", 0.0, 6.0, 1.0, 0.1,
                       help="ST depression induced by exercise")
    slope = st.selectbox("**Slope of Peak Exercise ST Segment**", 
                        ["Upsloping", "Flat", "Downsloping"])
    ca = st.slider("**Number of Major Vessels (0-3)**", 0, 3, 0,
                  help="Colored by fluoroscopy")
    thal = st.selectbox("**Thalassemia**", 
                       ["Normal", "Fixed Defect", "Reversible Defect"])

# Chest Pain Information
with st.expander("ℹ️ **About Chest Pain Types**"):
    st.markdown("""
    ### Chest Pain Type Explanations:
    
    **😟 Typical Angina (CP=0)**
    - Chest pain caused by reduced blood flow to heart muscle
    - Usually triggered by physical exertion or stress
    - Relieved by rest or medication
    
    **😖 Atypical Angina (CP=1)**
    - Chest pain that doesn't fit typical pattern
    - May occur at rest or with minimal exertion
    - Can be more difficult to diagnose
    
    **😐 Non-anginal Pain (CP=2)**
    - Chest pain not related to heart issues
    - Could be from muscles, lungs, digestive system
    - Still important to evaluate
    
    **😌 Asymptomatic (CP=3)**
    - No chest pain experienced
    - Heart disease may still be present without symptoms
    - Regular check-ups are important
    """)

# Convert inputs to model format
def prepare_inputs():
    # Extract CP value from the string (get the number in parentheses)
    cp_value = int(cp.split("(CP=")[1].replace(")", ""))
    
    return {
        'age': age,
        'sex': 1 if sex == "Male" else 0,
        'cp': cp_value,
        'trestbps': trestbps,
        'chol': chol,
        'fbs': 1 if fbs == "Yes" else 0,
        'restecg': ["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"].index(restecg),
        'thalach': thalach,
        'exang': 1 if exang == "Yes" else 0,
        'oldpeak': oldpeak,
        'slope': ["Upsloping", "Flat", "Downsloping"].index(slope),
        'ca': ca,
        'thal': ["Normal", "Fixed Defect", "Reversible Defect"].index(thal) + 1
    }

# Prediction button
st.markdown("---")
if st.button("🔍 **ANALYZE HEART DISEASE RISK**", type="primary"):
    with st.spinner("🔄 Analyzing patient data..."):
        # Get inputs
        patient_data = prepare_inputs()
        
        # Make prediction
        result = predict_heart_disease(patient_data)
    
    # Display results
    st.markdown("---")
    st.markdown("## 📊 Results")
    
    # Risk indicator
    if result['has_heart_disease']:
        risk_class = "high-risk"
        risk_icon = "⚠️"
        risk_text = "HIGH RISK OF HEART DISEASE"
        color = "#dc3545"
    else:
        risk_class = "low-risk"
        risk_icon = "✅"
        risk_text = "LOW RISK OF HEART DISEASE"
        color = "#28a745"
    
    st.markdown(f'<div class="result-box {risk_class}">'
                f'<h2 style="color: {color};">{risk_icon} {risk_text}</h2>'
                f'</div>', unsafe_allow_html=True)
    
    # Metrics in columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📈 **Probability**", f"{result['probability']:.1%}")
    
    with col2:
        st.metric("⚠️ **Risk Level**", result['risk_level'])
    
    with col3:
        st.metric("🩺 **Assessment**", 
                 "Disease Detected" if result['has_heart_disease'] 
                 else "No Disease")
    
    # Recommendation
    st.markdown("### 💡 Recommendation")
    if result['has_heart_disease']:
        st.error("""
        **🩺 Immediate Actions Required:**
        1. Consult a cardiologist as soon as possible
        2. Schedule comprehensive cardiac evaluation
        3. Consider lifestyle modifications
        4. Monitor symptoms regularly
        5. Follow up with primary care physician
        """)
    else:
        st.success("""
        **🌱 Healthy Lifestyle Maintenance:**
        1. Continue regular exercise (30 mins/day)
        2. Maintain balanced diet low in cholesterol
        3. Annual health check-ups recommended
        4. Monitor blood pressure regularly
        5. Avoid smoking and limit alcohol
        """)
    
    # Show input summary
    with st.expander("📋 View Patient Data Summary"):
        st.json(patient_data)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
    <p><strong>⚠️ Disclaimer:</strong> This tool is for educational and demonstration purposes only.</p>
    <p>It is not a substitute for professional medical advice, diagnosis, or treatment.</p>
    <p>Always seek the advice of your physician with any medical questions.</p>
</div>
""", unsafe_allow_html=True) 