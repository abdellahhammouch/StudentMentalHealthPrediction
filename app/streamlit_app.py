import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import MODEL_PATH, METRICS_PATH, HISTORY_PATH, LOGS_DIR, LABELS
from src.preprocessing import IQRCapper  # noqa: F401  (needed to load the saved pipeline)

st.set_page_config(page_title='Student mental health risk', layout='wide')
st.title('Student mental health risk (educational prototype)')
st.warning('Pedagogical project only. This model is NOT a diagnostic tool, NOT a clinical '
           'screening tool, and must never be used for disciplinary decisions or student selection.')

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error('No trained model found. Run the Airflow DAG "student_risk_pipeline" '
             '(or "python -m src.run_pipeline") first.')
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return json.load(open(METRICS_PATH))


model = load_model()
metrics = load_metrics()

tab_perf, tab_pred, tab_about = st.tabs(
    ['Model performance', 'Test one student', 'About / limits'])

# ---------------------------------------------------------------- performance
with tab_perf:
    st.caption(f"Evaluated on {metrics['n_test']} test students never seen during training "
               f"| trained on {metrics['trained_at']} | scikit-learn {metrics['sklearn_version']}")
    rep = metrics['report']
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Accuracy', f"{metrics['accuracy']:.3f}")
    c2.metric('ROC-AUC', f"{metrics['roc_auc']:.3f}")
    c3.metric('F1 macro', f"{rep['macro avg']['f1-score']:.3f}")
    c4.metric('Recall "High"', f"{rep['High']['recall']:.3f}")

    left, right = st.columns(2)
    with left:
        st.subheader('Metrics per class')
        table = pd.DataFrame(rep).T.loc[LABELS, ['precision', 'recall', 'f1-score']]
        st.dataframe(table.round(3))
    with right:
        st.subheader('Confusion matrix')
        cm = metrics['confusion_matrix']
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.imshow(cm, cmap='Blues')
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i][j], ha='center', va='center')
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        st.pyplot(fig)

    st.subheader('Coefficients of the "High" class')
    names = model.named_steps['prep'].get_feature_names_out()
    idx = list(model.classes_).index('High')
    coefs = pd.Series(model.named_steps['model'].coef_[idx], index=names).sort_values()
    st.bar_chart(coefs)
    st.caption('Associations in the data, not causes.')

    st.subheader('Pipeline runs history')
    if HISTORY_PATH.exists():
        st.dataframe(pd.read_csv(HISTORY_PATH).tail(10))
    fail_log = LOGS_DIR / 'failures.log'
    if fail_log.exists() and fail_log.stat().st_size > 0:
        with st.expander('Failures recorded by Airflow'):
            st.text(''.join(fail_log.read_text().splitlines(keepends=True)[-10:]))

# ---------------------------------------------------------------- one student
with tab_pred:
    st.subheader('Enter the values of a (fictional) student')
    with st.form('student_form'):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input('Age', 16, 40, 21)
        year = c1.number_input('Year of study', 1, 6, 2)
        gender = c1.selectbox('Gender', ['Female', 'Male', 'Non-binary'])
        sleep = c2.number_input('Sleep hours / night', 0.0, 14.0, 6.7, 0.1)
        study = c2.number_input('Study hours / week', 0.0, 60.0, 19.8, 0.5)
        gpa = c2.number_input('GPA (0-4)', 0.0, 4.0, 2.56, 0.01)
        social = c3.number_input('Social media hours / day', 0.0, 16.0, 6.0, 0.1)
        screen = c3.number_input('Screen time hours / day', 0.0, 18.0, 8.5, 0.1)
        attendance = c3.number_input('Attendance rate (%)', 0.0, 100.0, 85.0, 0.5)
        c4, c5, c6 = st.columns(3)
        stress = c4.slider('Financial stress (0-10)', 0.0, 10.0, 6.1, 0.1)
        support = c4.slider('Family support (0-10)', 0.0, 10.0, 6.7, 0.1)
        activity = c5.selectbox('Physical activity', ['Low', 'Moderate', 'High'], index=1)
        diet = c5.selectbox('Diet quality', ['Poor', 'Average', 'Good'], index=1)
        job = c6.selectbox('Part-time job', ['No', 'Yes'])
        history = c6.selectbox('Previous mental health history', ['No', 'Yes'])
        submitted = st.form_submit_button('Predict')

    if submitted:
        row = pd.DataFrame([{
            'Age': age, 'Year_of_Study': year, 'Sleep_Hours': sleep,
            'Study_Hours_Per_Week': study, 'GPA': gpa, 'Social_Media_Hours': social,
            'Screen_Time_Hours': screen, 'Financial_Stress': stress, 'Family_Support': support,
            'Attendance_Rate': attendance, 'Physical_Activity': activity, 'Diet_Quality': diet,
            'Part_Time_Job': job, 'Previous_Mental_Health_History': history, 'Gender': gender}])
        proba = pd.Series(model.predict_proba(row)[0], index=model.classes_).reindex(LABELS)
        st.success(f'Level estimated by the model (indicative only): **{proba.idxmax()}**')
        st.bar_chart(proba)
        st.info('This is a statistical estimate for teaching purposes. If you or someone you know '
                'is struggling, talk to a professional or to your institution\'s support service.')

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**Model**: Logistic Regression (C=10) inside a scikit-learn Pipeline (median/mode imputation,
IQR capping, ordinal and one-hot encoding, standardization), trained on 1600 students.

**Known limits**
- About 3 predictions out of 4 are correct: 1 student in 4 is misclassified.
- The "Medium" level is the hardest to predict.
- Accuracy is lower for records with missing values.
- The data shows associations, not causes.
- **Never use it for diagnosis, screening, discipline or student selection.**
""")
