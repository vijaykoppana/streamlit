import streamlit as st
import pandas as pd
import pickle
import os

# 1. Load the trained model
@st.cache_resource
def load_model():
    model_path = 'titanic_model.pkl'
    if not os.path.exists(model_path):
        st.error(f"Error: Model file '{model_path}' not found. Please ensure the trained model is available.")
        st.stop() # Stop the Streamlit app execution
    try:
        with open(model_path, 'rb') as file:
            return pickle.load(file)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

model = load_model()

# 2. Set up the Streamlit UI
st.title("🚢 Titanic Survival Predictor")
st.write("Enter the passenger's details below to predict if they would have survived.")

# Layout with columns
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
    age = st.number_input("Age", min_value=0.0, max_value=100.0, value=30.0)
    sibsp = st.number_input("Siblings/Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
    parch = st.number_input("Parents/Children Aboard (Parch)", min_value=0, max_value=10, value=0)

with col2:
    fare = st.number_input("Fare", min_value=0.0, value=32.0)
    sex = st.selectbox("Sex", ["Male", "Female"])
    embarked = st.selectbox("Port of Embarkation", ["C (Cherbourg)", "Q (Queenstown)", "S (Southampton)"])

# 3. Preprocess inputs to match the model's training data shape
sex_female = 1 if sex == "Female" else 0
sex_male = 1 if sex == "Male" else 0

embarked_c = 1 if "C" in embarked else 0
embarked_q = 1 if "Q" in embarked else 0
embarked_s = 1 if "S" in embarked else 0

# 4. Predict button
if st.button("Predict Survival"):
    # Create a dataframe with the exact columns used during training
    input_data = pd.DataFrame({
        'PassengerId': [9999], # Dummy ID since it was left in features_train
        'Pclass': [pclass],
        'Age': [age],
        'SibSp': [sibsp],
        'Parch': [parch],
        'Fare': [fare],
        'Sex_female': [sex_female],
        'Sex_male': [sex_male],
        'Embarked_C': [embarked_c],
        'Embarked_Q': [embarked_q],
        'Embarked_S': [embarked_s]
    })

    # Generate prediction
    prediction = model.predict(input_data)[0]

    # Display result
    st.markdown("---")
    if prediction == 1:
        st.success("🟢 Prediction: The passenger is likely to **SURVIVE**.")
    else:
        st.error("🔴 Prediction: The passenger is likely to **NOT SURVIVE**.")
