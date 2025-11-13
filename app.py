import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# Set page config
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🏥",
    layout="wide"
)

# App title and description
st.title('🏥 Diabetes Prediction App')
st.markdown("""
This app predicts the likelihood of diabetes based on patient clinical data using a trained Machine Learning model.
""")

# Load model with error handling
@st.cache_resource
def load_model():
    try:
        # Try to load the model artifacts
        artifacts = joblib.load('diabetes_model_artifacts.joblib')
        st.sidebar.success("✅ Model loaded successfully!")
        return artifacts
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.info("""
        Please make sure these files are in the same directory:
        - diabetes_model_artifacts.joblib
        - best_model.pkl
        - scaler.pkl
        - feature_names.txt
        """)
        return None

# Load the model
artifacts = load_model()

# Sidebar for user input
st.sidebar.header('📊 Patient Clinical Parameters')

def get_user_input():
    input_data = {}
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        input_data['Pregnancies'] = st.slider('Pregnancies', 0, 17, 3)
        input_data['Glucose'] = st.slider('Glucose Level', 50, 200, 120)
        input_data['BloodPressure'] = st.slider('Blood Pressure', 20, 130, 70)
        input_data['SkinThickness'] = st.slider('Skin Thickness', 0, 100, 20)
    
    with col2:
        input_data['Insulin'] = st.slider('Insulin', 0, 900, 80)
        input_data['BMI'] = st.slider('BMI', 10.0, 70.0, 25.0)
        input_data['DiabetesPedigreeFunction'] = st.slider('Diabetes Pedigree', 0.08, 2.5, 0.5)
        input_data['Age'] = st.slider('Age', 20, 100, 33)
    
    return pd.DataFrame([input_data])

# Get user input
input_df = get_user_input()

# Main content
if artifacts is not None:
    model = artifacts['model']
    scaler = artifacts['scaler']
    feature_names = artifacts['feature_names']
    
    # Display input features
    st.subheader('📋 Patient Input Features')
    st.dataframe(input_df, use_container_width=True)
    
    # Make prediction
    try:
        # Scale the input
        input_scaled = scaler.transform(input_df)
        
        # Get prediction
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)
        
        # Display results
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader('🎯 Prediction Result')
            if prediction[0] == 1:
                st.error('🔴 High Risk of Diabetes')
                st.balloons()
            else:
                st.success('🟢 Low Risk of Diabetes')
        
        with col2:
            st.subheader('📈 Risk Probability')
            risk_percentage = prediction_proba[0][1] * 100
            st.metric("Diabetes Risk", f"{risk_percentage:.1f}%")
            
            # Progress bar
            st.progress(int(risk_percentage))
        
        # Probability visualization
        st.subheader('📊 Probability Distribution')
        fig, ax = plt.subplots(figsize=(10, 3))
        probabilities = [prediction_proba[0][0] * 100, prediction_proba[0][1] * 100]
        labels = ['Low Risk', 'High Risk']
        colors = ['lightgreen', 'lightcoral']
        
        bars = ax.barh(labels, probabilities, color=colors)
        ax.set_xlim(0, 100)
        ax.set_xlabel('Probability (%)')
        ax.set_title('Diabetes Risk Probability')
        
        # Add value labels
        for bar, probability in zip(bars, probabilities):
            width = bar.get_width()
            ax.text(width + 1, bar.get_y() + bar.get_height()/2, 
                   f'{probability:.1f}%', ha='left', va='center', fontweight='bold')
        
        st.pyplot(fig)
        
    except Exception as e:
        st.error(f"❌ Prediction error: {str(e)}")

else:
    st.warning("""
    ⚠️ Model not loaded. Please ensure all model files are available.
    
    If deploying on Streamlit Cloud, make sure you've committed these files to your GitHub repository:
    - diabetes_model_artifacts.joblib
    - best_model.pkl  
    - scaler.pkl
    - feature_names.txt
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p><em>⚠️ Disclaimer: This is a demonstration app for educational purposes. 
    Always consult healthcare professionals for medical advice.</em></p>
</div>
""", unsafe_allow_html=True)
