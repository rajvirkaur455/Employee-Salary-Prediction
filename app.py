
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Salary Prediction | AI System",
    page_icon="💼",
    layout="wide"
)

# ---------------- LOAD MODELS ----------------
model = joblib.load("models/svr_model.pkl")
scaler = joblib.load("models/feature_scaler.pkl")
salary_scaler = joblib.load("models/salary_scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")
category_values = joblib.load("models/category_values.pkl")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #f4f6fb;
}

header {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1100px;
}

.hero {
    background: linear-gradient(120deg, #172554, #4338ca);
    padding: 38px;
    border-radius: 18px;
    color: white;
    margin-bottom: 30px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 10px;
}

.hero p {
    color: #e0e7ff;
    font-size: 16px;
}

.section-title {
    color: #172554;
    font-size: 23px;
    font-weight: 700;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #64748b;
    margin-bottom: 22px;
}

div.stButton > button {
    background: linear-gradient(90deg, #4338ca, #6366f1);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-size: 16px;
    font-weight: 600;
    width: 100%;
}

div.stButton > button:hover {
    color: white;
    border: 1px solid #4338ca;
}

.result-card {
    background: white;
    padding: 28px;
    border-radius: 15px;
    border-left: 5px solid #4f46e5;
    margin-top: 25px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.05);
}

.result-label {
    color: #64748b;
    font-size: 15px;
}

.result-value {
    color: #312e81;
    font-size: 34px;
    font-weight: 800;
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding-top: 35px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>💼 Employee Salary Prediction</h1>
    <p>AI-powered salary estimation based on employee
    experience, education and professional details.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- INPUT SECTION ----------------
st.markdown('<div class="section-title">Employee Information</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-subtitle">Enter the employee details below to estimate their salary.</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "🎂 Age",
            min_value=18,
            max_value=70,
            value=25
        )

        gender = st.selectbox(
            "👤 Gender",
            category_values["Gender"]
        )

        education = st.selectbox(
            "🎓 Education Level",
            category_values["Education Level"]
        )

    with col2:
        experience = st.number_input(
            "💼 Years of Experience",
            min_value=0.0,
            max_value=50.0,
            value=2.0,
            step=0.5
        )

        job_title = st.selectbox(
            "🏢 Job Title",
            category_values["Job Title"]
        )

    st.write("")

    predict_button = st.button(
        "✨ Predict Employee Salary",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------

# ---------------- PREDICTION ----------------
if predict_button:

    if age < 18 or age > 70:
        st.error("Please enter a valid age between 18 and 70.")

    elif experience < 0 or experience > age - 18:
        st.error(
            "Invalid experience! Experience cannot exceed "
            "the employee's working-age years."
        )

    else:
        input_encoded = pd.DataFrame(
    0,
    index=[0],
    columns=feature_columns
)
        input_encoded["Age"] = age
        input_encoded["Years of Experience"] = experience

        user_categories = {
            "Gender": gender,
            "Education Level": education,
            "Job Title": job_title
        }

        for col, value in user_categories.items():

            baseline = category_values[col][0]

            if value != baseline:
                dummy_column = f"{col}_{value}"

                if dummy_column in input_encoded.columns:
                    input_encoded[dummy_column] = 1

        scaled_input = scaler.transform(input_encoded)

        prediction_scaled = model.predict(scaled_input)

        prediction = salary_scaler.inverse_transform(
            prediction_scaled.reshape(-1, 1)
        )[0][0]

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Estimated Annual Salary</div>
            <div class="result-value">₹ {prediction:,.2f}</div>
            <p style="color:#64748b;">
                Prediction generated using the Support Vector Regression model.
            </p>
        </div>
        """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    Employee Salary Prediction System | Machine Learning Project
</div>
""", unsafe_allow_html=True)

# ---------------- MODEL COMPARISON ----------------

st.divider()

st.subheader("📊 Machine Learning Model Comparison")

comparison_data = {
    "Evaluation Metric": ["MAE", "MSE", "R² Score"],
    "Linear Regression": [
        13004.41,
        337806172.24,
        0.8812
    ],
    "Support Vector Regression": [
        10268.72,
        303812244.02,
        0.8931
    ]
}

comparison_df = pd.DataFrame(comparison_data)

st.dataframe(
    comparison_df,
    use_container_width=True,
    hide_index=True
)

st.success(
    "SVR performed better on the test dataset, "
    "with lower MAE and MSE and a higher R² score."
)
