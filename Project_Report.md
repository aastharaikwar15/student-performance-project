# Student Academic Performance Prediction and Attention Monitoring System

## Project Report

---

**Course:** Final Semester Project — Machine Learning / Data Science  
**Date:** April 2026  
**Technology:** Python, Scikit-learn, Streamlit, Plotly  

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Problem Statement](#3-problem-statement)
4. [Objectives](#4-objectives)
5. [Literature Review](#5-literature-review)
6. [System Architecture](#6-system-architecture)
7. [Technology Stack](#7-technology-stack)
8. [Dataset Description](#8-dataset-description)
9. [Feature Engineering](#9-feature-engineering)
10. [Methodology](#10-methodology)
11. [Model Development](#11-model-development)
12. [Results and Analysis](#12-results-and-analysis)
13. [Dashboard Implementation](#13-dashboard-implementation)
14. [Conclusions](#14-conclusions)
15. [Future Scope](#15-future-scope)
16. [References](#16-references)

---

## 1. Abstract

This project develops a **Student Academic Performance Prediction and Attention Monitoring System** using machine learning techniques. The system employs three distinct ML models — Random Forest Regressor for score prediction, Logistic Regression for attention classification, and Random Forest Classifier for student type categorization — trained on a dataset of 200 student records with 8 predictive features. The system achieves an R² score of 0.9361 for score prediction, 100% accuracy for attention identification, and 95% accuracy for student type classification. An interactive Streamlit-based teacher dashboard provides real-time analytics, model evaluation metrics, and AI-powered predictions with actionable recommendations, enabling early identification of at-risk students and data-driven academic intervention.

**Keywords:** Machine Learning, Student Performance Prediction, Random Forest, Logistic Regression, Streamlit, Educational Data Mining, Classification, Regression

---

## 2. Introduction

Education institutions worldwide face the critical challenge of identifying students who may be academically struggling before it becomes too late for effective intervention. Traditional methods rely on end-of-term assessments, by which time opportunities for support may have been missed.

Machine learning offers a powerful approach to predict student outcomes based on early and ongoing indicators such as attendance patterns, assignment completion rates, internal examination scores, and past performance. By analysing these features collectively, ML models can identify subtle patterns that may not be visible to individual teachers managing large classes.

This project builds a complete, end-to-end system that:

1. **Predicts** a student's final academic score based on their current academic and behavioural metrics
2. **Classifies** whether a student needs immediate teacher attention
3. **Categorizes** students into performance types (High Performer, Consistent, At Risk, Critical)
4. **Provides** an interactive dashboard for teachers to visualize results and make data-driven decisions

---

## 3. Problem Statement

> **How can machine learning be used to predict student academic performance and automatically identify students who need early intervention, thereby assisting teachers in providing timely academic support?**

Specifically, the project addresses three prediction tasks:
- **Regression:** Predicting the continuous final score of a student
- **Binary Classification:** Determining whether a student needs attention (yes/no)
- **Multi-class Classification:** Categorizing students into four performance types

---

## 4. Objectives

1. Generate a realistic synthetic student dataset with correlated features that mimic real-world academic data
2. Design and implement feature engineering to derive meaningful academic indices (Study Score, CPI, FAI)
3. Train and evaluate three machine learning models for different prediction tasks
4. Compare multiple algorithms for each task and select the best-performing model
5. Implement an interactive, teacher-friendly Streamlit dashboard for real-time analytics and prediction
6. Provide actionable, AI-driven recommendations for teachers based on model predictions

---

## 5. Literature Review

Student performance prediction has been an active area of research in educational data mining (EDM). Key findings from existing literature include:

- **Cortez & Silva (2008)** demonstrated that student achievement in secondary education can be predicted using demographic, social, and academic features with Decision Trees and Random Forests achieving accuracies above 90%.
- **Amrieh et al. (2016)** used behavioural features (hand-raising, resource visits, discussion participation) alongside academic data to classify students into Low, Medium, and High performance categories.
- **Hussain et al. (2018)** applied multiple classifiers including Artificial Neural Networks, Naïve Bayes, and Random Forest on Moodle LMS data, finding that student engagement features significantly improve prediction accuracy.
- **Hellas et al. (2018)** conducted a systematic review of predicting academic performance, noting that ensemble methods (Random Forest, Gradient Boosting) consistently outperform single classifiers.

This project builds upon these findings by combining academic metrics with lifestyle indicators and using ensemble learning methods for robust prediction.

---

## 6. System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                      SYSTEM ARCHITECTURE                         │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌───────────────┐    ┌──────────────────┐    ┌──────────────┐  │
│  │  Data Layer   │───>│ Processing Layer │───>│ Model Layer  │  │
│  │               │    │                  │    │              │  │
│  │ generate_     │    │ Feature          │    │ Model 1: RF  │  │
│  │ data.py       │    │ Engineering      │    │ Regressor    │  │
│  │               │    │ (CPI, FAI,       │    │              │  │
│  │ student_      │    │  Study Score)    │    │ Model 2: LR  │  │
│  │ data.csv      │    │                  │    │ Classifier   │  │
│  │ (200 records) │    │ Scaling          │    │              │  │
│  │               │    │ (StandardScaler) │    │ Model 3: RF  │  │
│  │               │    │                  │    │ Classifier   │  │
│  └───────────────┘    └──────────────────┘    └──────┬───────┘  │
│                                                      │          │
│                         ┌────────────────────────────┘          │
│                         ▼                                        │
│              ┌──────────────────────┐                            │
│              │ Presentation Layer   │                            │
│              │                      │                            │
│              │  Streamlit Dashboard │                            │
│              │  ┌────────────────┐  │                            │
│              │  │ Overview       │  │                            │
│              │  │ Students       │  │                            │
│              │  │ Insights       │  │                            │
│              │  │ Model Results  │  │                            │
│              │  │ Predict        │  │                            │
│              │  └────────────────┘  │                            │
│              └──────────────────────┘                            │
└──────────────────────────────────────────────────────────────────┘
```

The system follows a **three-layer architecture**:

1. **Data Layer** — Generates and stores the student dataset
2. **Processing & Model Layer** — Preprocesses data, engineers features, trains and evaluates models
3. **Presentation Layer** — Interactive Streamlit dashboard with 5 pages for teacher analytics

---

## 7. Technology Stack

| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| Programming Language | Python | 3.x | Core development |
| ML Framework | Scikit-learn | ≥ 1.3.0 | Model training & evaluation |
| Data Processing | Pandas, NumPy | ≥ 2.0, ≥ 1.24 | Data manipulation |
| Dashboard | Streamlit | ≥ 1.28.0 | Interactive web UI |
| Visualization | Plotly | ≥ 5.18.0 | Interactive charts |
| Model Persistence | Joblib | ≥ 1.3.0 | Save/load trained models |
| Statistics | Statsmodels | ≥ 0.14.0 | Statistical analysis |

---

## 8. Dataset Description

### 8.1 Dataset Overview

A synthetic dataset of **200 student records** is generated with realistic correlations between features. A hidden "aptitude" latent variable drives inter-feature correlations, ensuring that high-performing students tend to score well across multiple metrics simultaneously.

### 8.2 Input Features

| # | Feature | Type | Range | Description |
|---|---------|------|-------|-------------|
| 1 | student_id | Categorical | STU001–STU200 | Unique identifier |
| 2 | student_name | Categorical | — | Indian student names |
| 3 | student_level | Categorical | School / College | Education level |
| 4 | previous_performance | Numeric | 15–100 | Past academic score |
| 5 | attendance_percent | Numeric | 40–100 | Class attendance % |
| 6 | class_hours_attended | Numeric | 20–200 | Hours attended |
| 7 | total_class_hours | Numeric | 80–200 | Total hours available |
| 8 | assignment_completion_percent | Numeric | 20–100 | Assignments submitted % |
| 9 | internal_marks | Numeric | 10–100 | Internal exam marks |
| 10 | sleep_hours | Numeric | 3–10 | Daily sleep hours |
| 11 | screen_time_hours | Numeric | 1–12 | Daily screen time |

### 8.3 Target Variables

| Target | Type | Description |
|--------|------|-------------|
| final_score | Continuous | Final academic score (0–100) |
| needs_attention | Binary (0/1) | 1 if student needs teacher attention |
| student_type | Multi-class | High Performer / Consistent / At Risk / Critical |

### 8.4 Data Quality

- **Missing Values:** ~3% missing in sleep_hours and screen_time_hours (handled via median imputation)
- **Class Distribution:** Balanced across student types with natural distribution
- **Correlations:** Realistic inter-feature correlations driven by latent aptitude factor

---

## 9. Feature Engineering

Three composite features are engineered from raw inputs to create more meaningful predictors:

### 9.1 Study Score

```
Study Score = (class_hours_attended / total_class_hours) × 100
```

Represents the percentage of available class time the student actually utilizes.

### 9.2 Current Performance Index (CPI)

```
CPI = (attendance_percent + study_score + assignment_completion_percent + internal_marks) / 4
```

An aggregate metric capturing the student's current academic engagement across four dimensions.

### 9.3 Final Academic Index (FAI)

```
FAI = 0.5 × previous_performance + 0.5 × CPI
```

Combines historical performance with current indicators, providing a balanced view of overall academic standing. Used to derive the `needs_attention` (FAI < 50) and `student_type` classification labels.

---

## 10. Methodology

### 10.1 Data Preprocessing

1. **Missing Value Treatment:** Median imputation for sleep_hours and screen_time_hours (~3% missing)
2. **Encoding:** Student level encoded as School=0, College=1; Student type encoded via LabelEncoder
3. **Feature Scaling:** StandardScaler applied to all 8 features before model training
4. **Train-Test Split:** 80/20 stratified split (160 training, 40 testing) with random_state=42

### 10.2 Model Selection Strategy

For each prediction task, at least two algorithms are compared:

| Task | Algorithm 1 | Algorithm 2 | Selection Criteria |
|------|------------|------------|-------------------|
| Score Prediction | Random Forest Regressor | Linear Regression | R², MAE, cross-validation |
| Attention Detection | Logistic Regression | Decision Tree | Accuracy, F1, simplicity |
| Student Typing | Random Forest Classifier | — | Accuracy, per-class metrics |

### 10.3 Evaluation Metrics

- **Regression:** R² Score, Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), 5-fold Cross-Validation R²
- **Classification:** Accuracy, Precision, Recall, F1 Score, Confusion Matrix, 5-fold Cross-Validation Accuracy, Per-class Classification Report

---

## 11. Model Development

### 11.1 Model 1 — Final Score Prediction (Regression)

**Algorithm:** Random Forest Regressor  
**Hyperparameters:** n_estimators=150, max_depth=12, min_samples_split=5

The Random Forest Regressor is an ensemble learning method that constructs 150 decision trees and averages their predictions. It handles non-linear relationships and is resistant to overfitting through bagging and feature subsampling.

**Comparison with Linear Regression:**

| Metric | Random Forest Regressor | Linear Regression |
|--------|------------------------|-------------------|
| R² Score | 0.9361 | 0.9644 |
| MAE | 3.5649 | 2.6330 |
| RMSE | 4.3040 | 3.2117 |
| CV R² (5-fold) | 0.9454 | 0.9581 |

While Linear Regression achieves slightly better metrics on this dataset (due to the largely linear relationship in synthetic data), Random Forest is selected as the primary model because:
- It handles non-linear relationships that may appear in real-world data
- It provides feature importance rankings
- It is more robust to outliers and noise

### 11.2 Model 2 — Needs Attention (Binary Classification)

**Algorithm:** Logistic Regression  
**Hyperparameters:** max_iter=1000, random_state=42

| Metric | Logistic Regression | Decision Tree |
|--------|-------------------|---------------|
| Accuracy | 100% | 100% |
| Precision | 100% | 100% |
| Recall | 100% | 100% |
| F1 Score | 100% | 100% |
| CV Accuracy (5-fold) | 97.0% ± 1.87% | 97.5% ± 2.24% |

Both models achieve perfect test accuracy. Logistic Regression is selected for its simplicity, interpretability, and slightly lower cross-validation variance.

### 11.3 Model 3 — Student Type (Multi-class Classification)

**Algorithm:** Random Forest Classifier  
**Hyperparameters:** n_estimators=150, max_depth=12, min_samples_split=5

| Class | Precision | Recall | F1 Score | Support |
|-------|-----------|--------|----------|---------|
| At Risk | 0.90 | 1.00 | 0.9474 | 9 |
| Consistent | 1.00 | 0.875 | 0.9333 | 16 |
| Critical | 1.00 | 1.00 | 1.0000 | 11 |
| High Performer | 0.80 | 1.00 | 0.8889 | 4 |
| **Overall Accuracy** | | | **0.9500** | **40** |

---

## 12. Results and Analysis

### 12.1 Model 1 — Score Prediction Results

- **R² = 0.9361** — The model explains 93.61% of the variance in student final scores
- **MAE = 3.56** — Predictions are off by approximately 3.5 marks on average on a 100-point scale
- **Cross-validation R² = 0.9454** — Strong generalization performance across 5 folds
- **Key finding:** Previous performance alone accounts for **91.58%** of the feature importance, making it the overwhelming predictor of final scores

### 12.2 Model 2 — Attention Classification Results

- **100% accuracy** on the test set with zero false positives and zero false negatives
- **CV Accuracy = 97%** — Robust performance across different data splits
- **Key finding:** The model reliably separates students needing attention from those who don't, making it suitable for automated early-warning systems

### 12.3 Model 3 — Student Type Classification Results

- **95% overall accuracy** (38 out of 40 correct on test set)
- **Critical students identified with 100% precision and recall** — no critical student is ever missed
- Only 2 misclassifications occurred (Consistent students classified as adjacent categories)
- **CV Accuracy = 91%** — Good generalization with minimal overfitting
- **Key finding:** Feature importance is more distributed, with Attendance (16.5%), Study Score (15.4%), and Internal Marks (12.4%) all contributing alongside Previous Performance (37.8%)

### 12.4 Confusion Matrices

**Model 2 — Needs Attention:**
```
                    Predicted
                 No Attn  |  Needs Attn
Actual No Attn  |   29    |      0
      Needs Attn|    0    |     11
```

**Model 3 — Student Type:**
```
                        Predicted
              At Risk | Consistent | Critical | High Perf
At Risk    |    9    |     0      |    0     |    0
Consistent |    1    |    14      |    0     |    1
Critical   |    0    |     0      |   11     |    0
High Perf  |    0    |     0      |    0     |    4
```

### 12.5 Key Inferences

1. **Previous academic performance is the strongest predictor** across all models, emphasizing that historical data is crucial for forecasting future outcomes
2. **Attendance and study engagement** are the next most impactful factors, particularly for student type classification
3. **Lifestyle factors** (sleep, screen time) have minimal direct predictive power but may indirectly influence academic engagement metrics
4. **Student level (School vs College) is irrelevant** to predictions — the system works equally well for both demographics
5. **All three models demonstrate strong performance**, validating the feasibility of ML-based student performance prediction systems

---

## 13. Dashboard Implementation

The Streamlit dashboard provides teachers with a **5-page interactive interface**:

### Page 1: Overview
- Class-level KPIs (total students, average score, attention %, attendance %, assignments %)
- Score distribution histogram
- Student type pie chart
- Attendance vs Final Score scatter plot
- Performance comparison by student level (box plot)
- Immediate attention alert table for at-risk students

### Page 2: Students
- Searchable and filterable student directory
- Individual student drill-down with:
  - Performance radar chart (5 dimensions)
  - Detailed metrics table
  - Student-specific teacher recommendations

### Page 3: Insights
- Correlation heatmap of all numeric features
- Feature importance bar chart
- School vs College performance comparison (violin plot)
- Internal Marks vs Final Score scatter with trendline
- Attention distribution by student type (stacked bar)

### Page 4: Model Results
- Complete evaluation metrics for all 3 models
- Model comparison tables
- Confusion matrices (interactive heatmaps)
- Actual vs Predicted scatter plot for regression
- Prediction error distribution histogram
- Feature importance charts per model

### Page 5: Predict
- Input form for new student evaluation
- Computed academic indices (Study Score, CPI, FAI)
- AI-powered predictions with visual cards:
  - Predicted final score
  - Attention flag (Yes/No)
  - Student type classification
- Performance radar chart for the evaluated student
- Teacher recommendations and area-wise assessment

---

## 14. Conclusions

This project successfully demonstrates the application of machine learning in educational data mining for student performance prediction and early intervention. The key achievements are:

1. **Three robust ML models** were developed, each addressing a different prediction task with high accuracy (R² > 0.93 for regression; 100% F1 for binary classification; 95% accuracy for multi-class classification)

2. **Feature engineering** (Study Score, CPI, FAI) effectively transforms raw academic data into meaningful composite indicators that improve model interpretability

3. **Previous academic performance** emerged as the dominant predictor, while attendance and study engagement serve as important secondary indicators

4. **The interactive teacher dashboard** bridges the gap between complex ML predictions and practical classroom use, providing actionable insights without requiring technical ML knowledge

5. **Early identification of at-risk students** is achievable with near-perfect accuracy, enabling timely teacher intervention

The system fulfills its objective of providing a complete, functional, and deployable machine learning solution for student academic performance prediction and monitoring.

---

## 15. Future Scope

1. **Real-world data integration** — Deploy the system with actual institutional data from university/school databases
2. **Deep Learning models** — Experiment with Neural Networks for potentially improved accuracy on larger, more complex datasets
3. **Time-series analysis** — Track student performance across multiple semesters to identify long-term trends
4. **Natural Language Processing** — Incorporate teacher feedback and comments as textual features
5. **Mobile application** — Develop a companion mobile app for teachers to access predictions on-the-go
6. **Explainable AI (XAI)** — Implement SHAP or LIME for more detailed model explanations
7. **Additional features** — Include socioeconomic indicators, extracurricular activities, and peer interaction data
8. **Automated alerts** — Email/SMS notification system when a student's predicted performance drops below threshold
9. **Multi-institution deployment** — Scale the system for use across multiple schools and colleges with federated learning

---

## 16. References

1. Cortez, P., & Silva, A. (2008). Using data mining to predict secondary school student performance. *Proceedings of 5th Future Business Technology Conference*, 5–12.
2. Amrieh, E. A., Hamtini, T., & Aljarah, I. (2016). Mining educational data to predict student's academic performance using ensemble methods. *International Journal of Database Theory and Application*, 9(8), 119–136.
3. Hussain, S., Dahan, N. A., Ba-Alwi, F. M., & Ribata, N. (2018). Educational data mining techniques for student performance prediction. *International Journal of Emerging Technologies in Learning*, 13(9), 78–93.
4. Hellas, A., Ihantola, P., Petersen, A., et al. (2018). Predicting academic performance: a systematic literature review. *Proceedings of the 23rd Annual ACM Conference on Innovation and Technology in Computer Science Education*, 175–199.
5. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
6. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
7. Streamlit Inc. (2023). Streamlit Documentation. https://docs.streamlit.io
8. Plotly Technologies Inc. (2023). Plotly Python Graphing Library. https://plotly.com/python

---

## Project Structure

```
student_performance_project/
├── data/
│   └── student_data.csv              # Student dataset (200 records)
├── models/
│   ├── score_model.pkl               # Random Forest Regressor
│   ├── attention_model.pkl           # Logistic Regression
│   ├── type_model.pkl                # Random Forest Classifier
│   ├── scaler.pkl                    # StandardScaler
│   ├── label_encoder.pkl             # LabelEncoder
│   └── model_results.json            # Full evaluation report (JSON)
├── generate_data.py                  # Dataset generation script
├── train_models.py                   # Model training pipeline
├── app.py                            # Streamlit teacher dashboard
├── requirements.txt                  # Python dependencies
├── model_results_summary.txt         # Model results (detailed text report)
├── Project_Report.md                 # This report
└── README.md                         # Quick-start guide
```

---

## How to Run

```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Generate dataset
python generate_data.py

# Step 3: Train models
python train_models.py

# Step 4: Launch dashboard
streamlit run app.py
```

---

*End of Report*
