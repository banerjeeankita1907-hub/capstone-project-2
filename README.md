# EarlyTrack — CSDA Capstone II

Student Academic Risk Prediction and Early-Warning System.

## Run
`pip install -r requirements.txt && streamlit run app.py`

## Data provenance and limitations
The application generates 1,500 synthetic records at startup and trains Logistic Regression and Random Forest models on a stratified 80/20 split. No actual student records are used. Metrics apply only to this synthetic hold-out experiment. Scores are uncalibrated and are not probabilities of failure. Educational demonstration only; never use for grading, ranking, admissions, scholarships, discipline, or other consequential decisions. Human oversight is essential. Do not upload personally identifiable or sensitive student data.
