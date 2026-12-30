# Hospital Admission Probability Predictor

An interactive machine learning web application that estimates the probability of inpatient hospital admission for Emergency Department (ED) patients using triage vitals, arrival mode, demographics, and medical history. Built entirely with free, open-source Python libraries and packaged with ready-to-run synthetic data.

## Features
- **Single-Patient Prediction**: Real-time admission probability gauge, risk band classification (`Low`, `Moderate`, `High`), and automated clinical trigger highlights.
- **Batch CSV Scoring**: Upload a CSV of multiple ED patients to generate admission probabilities and risk bands, with a downloadable sample template and output file.
- **Multi-Model Benchmarking**: Trains and compares **Logistic Regression**, **Random Forest**, and **Gradient Boosting** classifiers with ROC curves, confusion matrices, and top feature importances.
- **Data Explorer**: Interactive charts exploring admission rates across ESI triage levels and chief complaints.

## Tech Stack
- **Python 3.9+**
- **Streamlit** (Interactive web UI)
- **scikit-learn** (Preprocessing pipelines & ML models)
- **pandas & NumPy** (Data handling & synthetic data generation)
- **Plotly** (Interactive gauge, ROC, confusion matrix, and EDA charts)

## Project Structure
```text
hospital_admission_predictor/
├── app.py                          # Main Streamlit web application
├── requirements.txt                # Open-source Python dependencies
├── README.md                       # Project documentation
├── data/
│   └── hospital_er_admissions.csv  # Pre-generated synthetic ED dataset (2,500 rows)
└── src/
    ├── __init__.py
    ├── generate_data.py            # Reproducible synthetic dataset generator
    └── model.py                    # Preprocessing, training, evaluation & risk scoring
```

## Setup & Run Commands
```bash
# 1. Unzip and navigate to the project directory
cd hospital_admission_predictor

# 2. (Optional) Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit app
streamlit run app.py
```

## Disclaimer
The included dataset (`data/hospital_er_admissions.csv`) is **synthetically generated** for educational, prototyping, and portfolio purposes. Do not use this application for real clinical decision-making.
