import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Student Package Predictor", page_icon="🎓")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

st.title("🎓 Student Package Predictor")
st.caption("Predicts expected placement package (LPA) from academic and profile details.")

col1, col2 = st.columns(2)

with col1:
    cgpa = st.slider("CGPA", 5.0, 10.0, 7.5, 0.01)
    internships = st.number_input("Internships", 0, 10, 1)
    projects = st.number_input("Projects", 0, 10, 2)
    workshops = st.number_input("Workshops / Certifications", 0, 10, 1)
    aptitude = st.slider("Aptitude Test Score", 0, 100, 70)
    soft_skills = st.slider("Soft Skills Rating", 1.0, 10.0, 6.5, 0.1)

with col2:
    extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
    placement_training = st.selectbox("Placement Training", ["Yes", "No"])
    ssc = st.slider("SSC (10th) Percentage", 0.0, 100.0, 78.0, 0.1)
    hsc = st.slider("HSC (12th) Percentage", 0.0, 100.0, 75.0, 0.1)
    backlogs = st.number_input("Backlogs", 0, 20, 0)

input_df = pd.DataFrame([{
    "CGPA": cgpa,
    "Internships": internships,
    "Projects": projects,
    "Workshops_Certifications": workshops,
    "AptitudeTestScore": aptitude,
    "SoftSkills_Rating": soft_skills,
    "ExtracurricularActivities": 1 if extracurricular == "Yes" else 0,
    "PlacementTraining": 1 if placement_training == "Yes" else 0,
    "SSC_Percentage": ssc,
    "HSC_Percentage": hsc,
    "Backlogs": backlogs
}])

if st.button("Predict Package"):
    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Package: **{prediction:.2f} LPA**")
    st.caption("This model was trained on synthetic data with R² ≈ 0.68 — treat this as an estimate, not a guarantee.")

with st.expander("About this model"):
    st.write(
        "Linear Regression trained on a synthetic student-placement dataset (1,000 records). "
        "Test R² ≈ 0.676 — roughly 68% of package variation is explained by these features; "
        "the rest reflects real-world randomness the model can't capture."
    )
    