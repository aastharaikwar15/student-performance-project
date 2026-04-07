# Student Academic Performance Prediction and Attention Monitoring System

## Overview
This system helps teachers and institutions identify students who may need academic support at an early stage, based on previous performance and present academic behaviour. It uses machine learning to predict student outcomes and classify them into performance categories.

## Features
- **3 ML Models**: Score prediction (regression), attention classification (binary), student type classification (multi-class)
- **Teacher Dashboard**: Streamlit-based analytics dashboard for teachers
- **Live Predictions**: Enter student data and get instant AI-powered predictions
- **Model Evaluation**: Full training results with metrics, confusion matrices, and comparisons

## Tech Stack
- **Python** — core language
- **Streamlit** — dashboard UI
- **Scikit-learn** — machine learning
- **Pandas / NumPy** — data processing
- **Plotly** — interactive charts
- **Joblib** — model serialization

## Project Structure
```
student_performance_project/
├── data/
│   └── student_data.csv          # Student dataset (200 records)
├── models/
│   ├── score_model.pkl           # Random Forest Regressor
│   ├── attention_model.pkl       # Logistic Regression / Decision Tree
│   ├── type_model.pkl            # Random Forest Classifier
│   ├── scaler.pkl                # StandardScaler
│   ├── label_encoder.pkl         # LabelEncoder
│   └── model_results.json        # Full evaluation report
├── generate_data.py              # Dataset generation
├── train_models.py               # Model training pipeline
├── app.py                        # Streamlit teacher dashboard
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## How to Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Generate data
```bash
python generate_data.py
```

### Step 3: Train models
```bash
python train_models.py
```

### Step 4: Launch dashboard
```bash
streamlit run app.py
```

## Models

| Model | Type | Algorithm | Target |
|-------|------|-----------|--------|
| Model 1 | Regression | Random Forest Regressor | Final Score |
| Model 2 | Binary Classification | Logistic Regression | Needs Attention (Yes/No) |
| Model 3 | Multi-class Classification | Random Forest Classifier | Student Type |

## Student Types
- **High Performer** — FAI ≥ 85
- **Consistent** — 65 ≤ FAI < 85
- **At Risk** — 50 ≤ FAI < 65
- **Critical** — FAI < 50

## Engineered Features
- **Study Score** = (class_hours_attended / total_class_hours) × 100
- **CPI** = (attendance + study_score + assignment_completion + internal_marks) / 4
- **FAI** = 0.5 × previous_performance + 0.5 × CPI
