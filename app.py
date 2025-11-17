import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os # Import os to check for files

# --- 1. LOAD THE SAVED MODEL AND COLUMNS ---

# --- DEBUGGING: Check if files exist before loading ---
model_path = 'churn_model.joblib'
columns_path = 'model_columns.joblib'

if not os.path.exists(model_path):
    st.error(f"Error: Model file not found at {model_path}")
    st.stop() # Stop the app if file is missing
if not os.path.exists(columns_path):
    st.error(f"Error: Columns file not found at {columns_path}")
    st.stop() # Stop the app if file is missing

# Load the model and columns
try:
    model = joblib.load(model_path)
    model_columns = joblib.load(columns_path)
except Exception as e:
    st.error(f"Error loading joblib files: {e}")
    st.stop()


# --- 2. CREATE THE APP HEADER ---
st.set_page_config(page_title="Customer Churn Predictor", layout="centered")
st.title('FutureTel: Customer Churn Predictor 📈')
st.write("Enter your customer's details below to predict if they will churn (leave) or not.")


# --- 3. CREATE THE INPUT WIDGETS FOR USER ---
st.subheader('Customer Details')
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox('Gender', ('Male', 'Female'))
    SeniorCitizen = st.selectbox('Senior Citizen', (0, 1), format_func=lambda x: 'Yes' if x == 1 else 'No')
    Partner = st.selectbox('Partner', ('Yes', 'No'))
    Dependents = st.selectbox('Dependents', ('Yes', 'No'))
    tenure = st.slider('Tenure (Months)', 0, 72, 12)
    PhoneService = st.selectbox('Phone Service', ('Yes', 'No'))
    MultipleLines = st.selectbox('Multiple Lines', ('No phone service', 'No', 'Yes'))

with col2:
    InternetService = st.selectbox('Internet Service', ('DSL', 'Fiber optic', 'No'))
    OnlineSecurity = st.selectbox('Online Security', ('No', 'Yes', 'No internet service'))
    OnlineBackup = st.selectbox('Online Backup', ('Yes', 'No', 'No internet service'))
    DeviceProtection = st.selectbox('Device Protection', ('No', 'Yes', 'No internet service'))
    TechSupport = st.selectbox('Tech Support', ('No', 'Yes', 'No internet service'))
    StreamingTV = st.selectbox('Streaming TV', ('No', 'Yes', 'No internet service'))
    StreamingMovies = st.selectbox('Streaming Movies', ('No', 'Yes', 'No internet service'))

st.subheader('Contract & Payment')
col3, col4, col5 = st.columns(3)

with col3:
    Contract = st.selectbox('Contract', ('Month-to-month', 'One year', 'Two year'))
with col4:
    PaperlessBilling = st.selectbox('Paperless Billing', ('Yes', 'No'))
with col5:
    PaymentMethod = st.selectbox('Payment Method', ('Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'))

MonthlyCharges = st.slider('Monthly Charges ($)', 0.0, 120.0, 50.0, 0.01)
TotalCharges = st.number_input('Total Charges ($)', min_value=0.0, value=1000.0, step=1.0)


# --- 4. PREPARE THE INPUT DATA FOR THE MODEL ---
def preprocess_inputs(data):
    """Converts user inputs into the correct format for the model."""
    processed_data = data.copy()

    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
    for col in binary_cols:
        processed_data[col] = 1 if processed_data[col] == 'Yes' else 0

    processed_data['gender'] = 1 if processed_data['gender'] == 'Male' else 0

    if processed_data['MultipleLines'] == 'No phone service':
        processed_data['MultipleLines'] = 1
    elif processed_data['MultipleLines'] == 'No':
        processed_data['MultipleLines'] = 0
    else: # 'Yes'
        processed_data['MultipleLines'] = 2

    if processed_data['InternetService'] == 'DSL':
        processed_data['InternetService'] = 0
    elif processed_data['InternetService'] == 'Fiber optic':
        processed_data['InternetService'] = 1
    else: # 'No'
        processed_data['InternetService'] = 2

    net_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in net_cols:
        if processed_data[col] == 'No internet service':
            processed_data[col] = 1
        elif processed_data[col] == 'No':
            processed_data[col] = 0
        else: # 'Yes'
            processed_data[col] = 2

    if processed_data['Contract'] == 'Month-to-month':
        processed_data['Contract'] = 0
    elif processed_data['Contract'] == 'One year':
        processed_data['Contract'] = 1
    else: # 'Two year'
        processed_data['Contract'] = 2

    # --- THIS WAS THE BUG I FIXED ---
    # The code was 'processed_data[PaymentMethod] = 2' (using a variable)
    # It needs to be 'processed_data['PaymentMethod']' (using a string)
    if processed_data['PaymentMethod'] == 'Electronic check':
        processed_data['PaymentMethod'] = 2
    elif processed_data['PaymentMethod'] == 'Mailed check':
        processed_data['PaymentMethod'] = 3
    elif processed_data['PaymentMethod'] == 'Bank transfer (automatic)':
        processed_data['PaymentMethod'] = 0
    else: # 'Credit card (automatic)'
        processed_data['PaymentMethod'] = 1

    # Ensure all columns are in the correct order
    final_df = pd.DataFrame([processed_data], columns=model_columns)
    return final_df


# --- 5. CREATE THE PREDICTION BUTTON ---
if st.button('Predict Churn', type="primary"):

    user_input = {
        'gender': gender, 'SeniorCitizen': SeniorCitizen, 'Partner': Partner, 'Dependents': Dependents,
        'tenure': tenure, 'PhoneService': PhoneService, 'MultipleLines': MultipleLines,
        'InternetService': InternetService, 'OnlineSecurity': OnlineSecurity, 'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection, 'TechSupport': TechSupport, 'StreamingTV': StreamingTV,
        'StreamingMovies': StreamingMovies, 'Contract': Contract, 'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod, 'MonthlyCharges': MonthlyCharges, 'TotalCharges': TotalCharges
    }

    try:
        processed_input = preprocess_inputs(user_input)

        prediction_proba = model.predict_proba(processed_input)
        prediction = model.predict(processed_input)
        churn_probability = prediction_proba[0][1] * 100

        if prediction[0] == 1:
            st.error(f'**Prediction: Customer is likely to CHURN** (Probability: {churn_probability:.2f}%)')
            st.warning('Recommendation: Offer a retention discount or specialized support.')
        else:
            st.success(f'**Prediction: Customer is likely to STAY** (Probability: {100 - churn_probability:.2f}%)')
            st.balloons()

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")