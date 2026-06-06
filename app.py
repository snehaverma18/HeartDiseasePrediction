import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="🫀",
    layout="wide"
)
pipeline = joblib.load(
    "heart_pipeline.pkl"
)
st.title(
    "🫀 Heart Disease Prediction System"
)

st.markdown(
    "Predict heart disease risk using Machine Learning."
)
st.sidebar.success(
    "Model Accuracy: 87.5%"
)
col1,col2 = st.columns(2)

with col1:
    age = st.number_input("Age",20,100,40)
    trestbps = st.number_input("Resting BP",80,250,120)
    chol = st.number_input("Cholesterol",100,700,200)

with col2:
    thalch = st.number_input("Max Heart Rate",50,250,150)
    oldpeak = st.number_input("Old Peak",0.0,10.0,1.0,help="ST depression induced by exercise relative to rest")
    ca = st.number_input("CA",0,4,0, help="Number of major coronary vessels colored by fluoroscopy"  )


sex = st.selectbox(
    "Sex",
    ["Male","Female"]
)
cp = st.selectbox(
    "Chest Pain Type",
    [
        "typical angina",
        "atypical angina",
        "non-anginal",
        "asymptomatic"
    ]
)
restecg = st.selectbox(
    "Rest ECG",
    [
        "normal",
        "lv hypertrophy",
        "st-t abnormality"
    ]
)
slope = st.selectbox(
    "Slope",
    [
        "upsloping",
        "flat",
        "downsloping"
    ]
)
thal = st.selectbox(
    "Thal",
    [
        "normal",
        "fixed defect",
        "reversable defect"
    ]
)
fbs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl",
    [True, False]
)
exang = st.selectbox(
    "Exercise Induced Angina",
    [True, False]
)

st.markdown("""
<style>
.stButton > button {
    background-color: green;
    color: white;
    font-weight: bold;
    border-radius: 8px;
    border: none;
}

.stButton > button:hover {
    background-color: darkgreen;
    color: white;
}
</style>
""", unsafe_allow_html=True)

if st.button("Predict"):

    input_df = pd.DataFrame({
        'age':[age],
        'trestbps':[trestbps],
        'chol':[chol],
        'thalch':[thalch],
        'oldpeak':[oldpeak],
        'ca':[ca],
        'sex':[sex],
        'cp':[cp],
        'restecg':[restecg],
        'slope':[slope],
        'thal':[thal],
        'fbs':[fbs],
        'exang':[exang]
    })

    prediction = pipeline.predict(input_df)

    probability = pipeline.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")

    if probability < 0.3:
        st.success("🟢 Low Risk")
    elif probability < 0.7:
        st.warning("🟡 Moderate Risk")
    else:
        st.error("🔴 High Risk")

    st.metric(
        "Risk Probability",
        f"{probability*100:.2f}%"
    )
    model=pipeline.named_steps['model']
    preprocessor = pipeline.named_steps['preprocessor']
    input_processed = preprocessor.transform(input_df)
    feature_names = preprocessor.get_feature_names_out()

    clean_feature_names = []

    for name in feature_names:
        name = name.replace("num__", "")
        name = name.replace("cat__", "")
        name = name.replace("remainder__", "")
        name = name.replace("cp_", "Chest Pain: ")
        name = name.replace("sex_", "Sex: ")
        name = name.replace("slope_", "Slope: ")
        name = name.replace("thal_", "Thal: ")
        name = name.replace("restecg_", "Rest ECG: ")
        name = name.replace("exang_", "Exercise Angina: ")
        name = name.replace("fbs_", "Fasting BS: ")
        clean_feature_names.append(name)





   
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_processed)
    st.subheader("🧠 Why Did The Model Predict This?")
    st.write("SHAP Shape:", np.array(shap_values).shape)
    shap_array = np.array(shap_values)
    if len(shap_array.shape) == 2:
        impact_values = shap_array[0]
    elif len(shap_array.shape) == 3:
        impact_values = shap_array[0, :, 1]
    else:
        st.error(f"Unexpected SHAP shape: {shap_array.shape}")
        st.stop()
    contributions = pd.DataFrame({
        "Feature": clean_feature_names,
        "Impact": impact_values
    })
    

    contributions["Effect"] = contributions["Impact"].apply(
    lambda x: "⬆️ Increased Risk"
    if x > 0
    else "⬇️ Decreased Risk"
    )
    contributions = contributions.reindex(
    contributions["Impact"].abs()
    .sort_values(ascending=False)
    .index
    )
    st.subheader("🧠 Why Did The Model Predict This?")
    st.dataframe(
    contributions[
        ["Feature", "Impact", "Effect"]
    ].head(10))
    

  
   

model = pipeline.named_steps['model']

feature_names = pipeline.named_steps[
    'preprocessor'
].get_feature_names_out()

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': model.feature_importances_
})

feature_mapping = {
    'num__age': 'Age',
    'num__trestbps': 'Resting Blood Pressure',
    'num__chol': 'Cholesterol',
    'num__thalch': 'Maximum Heart Rate',
    'num__oldpeak': 'Old Peak',
    'num__ca': 'Number of Major Vessels',

    'cat__sex_Male': 'Male Gender',
    'cat__cp_atypical angina': 'Atypical Angina',
    'cat__cp_non-anginal': 'Non-Anginal Chest Pain',

    'remainder__exang': 'Exercise Induced Angina'
}

importance_df['Feature'] = importance_df['Feature'].replace(feature_mapping)



top10 = importance_df.sort_values(
    by='Importance',
    ascending=True
).tail(10)

fig, ax = plt.subplots(figsize=(12,6))

ax.barh(
    top10['Feature'],
    top10['Importance']
)

ax.set_title(
    "Top Factors Influencing Heart Disease Prediction"
)

ax.set_xlabel("Importance Score")

plt.tight_layout()

st.pyplot(fig)