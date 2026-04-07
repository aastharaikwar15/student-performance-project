"""
train_models.py
----------------
Loads the student dataset, preprocesses it, trains 3 ML models,
evaluates them with full metrics, and saves trained artefacts + a
JSON report to the models/ directory.

Model 1 – Final Score Prediction   (Linear Regression vs Random Forest Regressor)
Model 2 – Needs Attention          (Logistic Regression vs Decision Tree)
Model 3 – Student Type             (Random Forest Classifier)

The evaluation report (model_results.json) is consumed by the dashboard
so that teachers can see full AI model performance without re-training.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)
import joblib

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "student_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ═══════════════════════════════════════════════════════════════════
print("=" * 65)
print("  STUDENT PERFORMANCE MODEL TRAINING PIPELINE")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
print(f"\n[DATA] Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")

# ═══════════════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ═══════════════════════════════════════════════════════════════════
print("\n-- Preprocessing " + "-" * 48)

# Fill missing optional columns
for col in ["sleep_hours", "screen_time_hours"]:
    if col in df.columns:
        median_val = df[col].median()
        missing = df[col].isna().sum()
        if missing > 0:
            print(f"   Filling {missing} missing values in '{col}' with median ({median_val})")
            df[col] = df[col].fillna(median_val)

# Encode student_level:  School=0, College=1
df["student_level_encoded"] = df["student_level"].map({"School": 0, "College": 1})

# Encode student_type with LabelEncoder
le = LabelEncoder()
df["student_type_encoded"] = le.fit_transform(df["student_type"])
joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
print(f"   LabelEncoder classes: {list(le.classes_)}")

# ═══════════════════════════════════════════════════════════════════
# 3. FEATURE SELECTION
# ═══════════════════════════════════════════════════════════════════
FEATURES = [
    "student_level_encoded",
    "previous_performance",
    "attendance_percent",
    "study_score",
    "assignment_completion_percent",
    "internal_marks",
    "sleep_hours",
    "screen_time_hours",
]

X = df[FEATURES]

TARGET_SCORE = "final_score"
TARGET_ATTENTION = "needs_attention"
TARGET_TYPE = "student_type_encoded"

y_score = df[TARGET_SCORE]
y_attention = df[TARGET_ATTENTION]
y_type = df[TARGET_TYPE]

# Train-test split (80/20)
X_train, X_test, y_score_train, y_score_test = train_test_split(
    X, y_score, test_size=0.2, random_state=42
)
_, _, y_att_train, y_att_test = train_test_split(
    X, y_attention, test_size=0.2, random_state=42
)
_, _, y_type_train, y_type_test = train_test_split(
    X, y_type, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
print(f"\n   Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# Dictionary to store all results for the dashboard
results = {
    "dataset_info": {
        "total_records": int(df.shape[0]),
        "train_size": int(X_train.shape[0]),
        "test_size": int(X_test.shape[0]),
        "features_used": FEATURES,
        "num_features": len(FEATURES),
    },
    "models": {}
}

# ═══════════════════════════════════════════════════════════════════
# 4. MODEL 1 — FINAL SCORE PREDICTION (REGRESSION)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  MODEL 1 - FINAL SCORE PREDICTION (REGRESSION)")
print("=" * 65)

# 4a. Linear Regression (comparison)
lr = LinearRegression()
lr.fit(X_train_scaled, y_score_train)
lr_pred = lr.predict(X_test_scaled)

lr_r2 = round(r2_score(y_score_test, lr_pred), 4)
lr_mae = round(mean_absolute_error(y_score_test, lr_pred), 4)
lr_rmse = round(np.sqrt(mean_squared_error(y_score_test, lr_pred)), 4)

# Cross-validation for LR
lr_cv = cross_val_score(lr, scaler.transform(X), y_score, cv=5, scoring="r2")

print("\n  [LR] Linear Regression:")
print(f"     R² Score : {lr_r2}")
print(f"     MAE      : {lr_mae}")
print(f"     RMSE     : {lr_rmse}")
print(f"     CV R² (5-fold): {lr_cv.mean():.4f} ± {lr_cv.std():.4f}")

# 4b. Random Forest Regressor (primary)
rfr = RandomForestRegressor(n_estimators=150, random_state=42, max_depth=12, min_samples_split=5)
rfr.fit(X_train_scaled, y_score_train)
rfr_pred = rfr.predict(X_test_scaled)

rfr_r2 = round(r2_score(y_score_test, rfr_pred), 4)
rfr_mae = round(mean_absolute_error(y_score_test, rfr_pred), 4)
rfr_rmse = round(np.sqrt(mean_squared_error(y_score_test, rfr_pred)), 4)

# Cross-validation for RF
rfr_cv = cross_val_score(rfr, scaler.transform(X), y_score, cv=5, scoring="r2")

print("\n  [RF] Random Forest Regressor (PRIMARY):")
print(f"     R² Score : {rfr_r2}")
print(f"     MAE      : {rfr_mae}")
print(f"     RMSE     : {rfr_rmse}")
print(f"     CV R² (5-fold): {rfr_cv.mean():.4f} ± {rfr_cv.std():.4f}")

joblib.dump(rfr, os.path.join(MODEL_DIR, "score_model.pkl"))
print("\n  [OK] Saved: score_model.pkl")

# Store regression results
results["models"]["score_prediction"] = {
    "task": "Regression",
    "primary_model": "Random Forest Regressor",
    "comparison_model": "Linear Regression",
    "primary": {
        "name": "Random Forest Regressor",
        "r2_score": rfr_r2,
        "mae": rfr_mae,
        "rmse": rfr_rmse,
        "cv_r2_mean": round(rfr_cv.mean(), 4),
        "cv_r2_std": round(rfr_cv.std(), 4),
        "n_estimators": 150,
        "max_depth": 12,
    },
    "comparison": {
        "name": "Linear Regression",
        "r2_score": lr_r2,
        "mae": lr_mae,
        "rmse": lr_rmse,
        "cv_r2_mean": round(lr_cv.mean(), 4),
        "cv_r2_std": round(lr_cv.std(), 4),
    },
    "actual_vs_predicted": {
        "actual": y_score_test.tolist(),
        "predicted_rf": rfr_pred.tolist(),
        "predicted_lr": lr_pred.tolist(),
    },
}

# Feature importance
feat_importance = dict(zip(FEATURES, [round(float(x), 4) for x in rfr.feature_importances_]))
results["models"]["score_prediction"]["feature_importance"] = feat_importance

# ═══════════════════════════════════════════════════════════════════
# 5. MODEL 2 — NEEDS ATTENTION (BINARY CLASSIFICATION)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  MODEL 2 - NEEDS ATTENTION (BINARY CLASSIFICATION)")
print("=" * 65)

# 5a. Logistic Regression
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_att_train)
log_pred = log_reg.predict(X_test_scaled)

log_acc = round(accuracy_score(y_att_test, log_pred), 4)
log_prec = round(precision_score(y_att_test, log_pred, zero_division=0), 4)
log_rec = round(recall_score(y_att_test, log_pred, zero_division=0), 4)
log_f1 = round(f1_score(y_att_test, log_pred, zero_division=0), 4)

log_cv = cross_val_score(log_reg, scaler.transform(X), y_attention, cv=5, scoring="accuracy")

print("\n  [LOG] Logistic Regression:")
print(f"     Accuracy  : {log_acc}")
print(f"     Precision : {log_prec}")
print(f"     Recall    : {log_rec}")
print(f"     F1 Score  : {log_f1}")
print(f"     CV Accuracy (5-fold): {log_cv.mean():.4f} ± {log_cv.std():.4f}")

# 5b. Decision Tree (comparison)
dtc = DecisionTreeClassifier(random_state=42, max_depth=5)
dtc.fit(X_train_scaled, y_att_train)
dtc_pred = dtc.predict(X_test_scaled)

dtc_acc = round(accuracy_score(y_att_test, dtc_pred), 4)
dtc_prec = round(precision_score(y_att_test, dtc_pred, zero_division=0), 4)
dtc_rec = round(recall_score(y_att_test, dtc_pred, zero_division=0), 4)
dtc_f1 = round(f1_score(y_att_test, dtc_pred, zero_division=0), 4)

dtc_cv = cross_val_score(dtc, scaler.transform(X), y_attention, cv=5, scoring="accuracy")

print("\n  [DT] Decision Tree Classifier:")
print(f"     Accuracy  : {dtc_acc}")
print(f"     Precision : {dtc_prec}")
print(f"     Recall    : {dtc_rec}")
print(f"     F1 Score  : {dtc_f1}")
print(f"     CV Accuracy (5-fold): {dtc_cv.mean():.4f} ± {dtc_cv.std():.4f}")

# Pick the better model (prefer logistic regression for equal accuracy — simpler)
if log_acc >= dtc_acc:
    best_att = log_reg
    best_att_name = "Logistic Regression"
    best_att_metrics = {"accuracy": log_acc, "precision": log_prec, "recall": log_rec, "f1": log_f1,
                        "cv_accuracy_mean": round(log_cv.mean(), 4), "cv_accuracy_std": round(log_cv.std(), 4)}
else:
    best_att = dtc
    best_att_name = "Decision Tree"
    best_att_metrics = {"accuracy": dtc_acc, "precision": dtc_prec, "recall": dtc_rec, "f1": dtc_f1,
                        "cv_accuracy_mean": round(dtc_cv.mean(), 4), "cv_accuracy_std": round(dtc_cv.std(), 4)}

joblib.dump(best_att, os.path.join(MODEL_DIR, "attention_model.pkl"))
print(f"\n  [OK] Saved: attention_model.pkl  (best: {best_att_name})")

# Confusion Matrix
cm_att = confusion_matrix(y_att_test, best_att.predict(X_test_scaled))
print(f"\n  Confusion Matrix ({best_att_name}):")
print(f"     {cm_att}")

results["models"]["needs_attention"] = {
    "task": "Binary Classification",
    "selected_model": best_att_name,
    "logistic_regression": {
        "accuracy": log_acc, "precision": log_prec, "recall": log_rec, "f1": log_f1,
        "cv_accuracy_mean": round(log_cv.mean(), 4), "cv_accuracy_std": round(log_cv.std(), 4),
    },
    "decision_tree": {
        "accuracy": dtc_acc, "precision": dtc_prec, "recall": dtc_rec, "f1": dtc_f1,
        "cv_accuracy_mean": round(dtc_cv.mean(), 4), "cv_accuracy_std": round(dtc_cv.std(), 4),
    },
    "confusion_matrix": cm_att.tolist(),
    "labels": ["No Attention (0)", "Needs Attention (1)"],
}

# ═══════════════════════════════════════════════════════════════════
# 6. MODEL 3 — STUDENT TYPE (MULTI-CLASS CLASSIFICATION)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  MODEL 3 - STUDENT TYPE (MULTI-CLASS CLASSIFICATION)")
print("=" * 65)

rfc = RandomForestClassifier(n_estimators=150, random_state=42, max_depth=12, min_samples_split=5)
rfc.fit(X_train_scaled, y_type_train)
rfc_pred = rfc.predict(X_test_scaled)

rfc_acc = round(accuracy_score(y_type_test, rfc_pred), 4)

rfc_cv = cross_val_score(rfc, scaler.transform(X), y_type, cv=5, scoring="accuracy")

print(f"\n  [RF] Random Forest Classifier:")
print(f"     Accuracy : {rfc_acc}")
print(f"     CV Accuracy (5-fold): {rfc_cv.mean():.4f} ± {rfc_cv.std():.4f}")

# Classification report as dict
cr = classification_report(y_type_test, rfc_pred, target_names=le.classes_, zero_division=0, output_dict=True)
print(f"\n  Classification Report:")
print(classification_report(y_type_test, rfc_pred, target_names=le.classes_, zero_division=0))

cm_type = confusion_matrix(y_type_test, rfc_pred)
print("  Confusion Matrix:")
print(f"     {cm_type}")

joblib.dump(rfc, os.path.join(MODEL_DIR, "type_model.pkl"))
print("\n  [OK] Saved: type_model.pkl")

# Build per-class metrics for the report
class_metrics = {}
for cls_name in le.classes_:
    if cls_name in cr:
        class_metrics[cls_name] = {
            "precision": round(cr[cls_name]["precision"], 4),
            "recall": round(cr[cls_name]["recall"], 4),
            "f1_score": round(cr[cls_name]["f1-score"], 4),
            "support": int(cr[cls_name]["support"]),
        }

results["models"]["student_type"] = {
    "task": "Multi-Class Classification",
    "model": "Random Forest Classifier",
    "accuracy": rfc_acc,
    "cv_accuracy_mean": round(rfc_cv.mean(), 4),
    "cv_accuracy_std": round(rfc_cv.std(), 4),
    "n_estimators": 150,
    "max_depth": 12,
    "class_metrics": class_metrics,
    "confusion_matrix": cm_type.tolist(),
    "class_labels": list(le.classes_),
    "feature_importance": dict(zip(FEATURES, [round(float(x), 4) for x in rfc.feature_importances_])),
}

# ═══════════════════════════════════════════════════════════════════
# 7. FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  FEATURE IMPORTANCE (Random Forest Regressor)")
print("=" * 65)

importances = rfr.feature_importances_
for feat, imp in sorted(zip(FEATURES, importances), key=lambda x: -x[1]):
    bar = "#" * int(imp * 50)
    print(f"   {feat:<35s} {imp:.4f}  {bar}")

# ═══════════════════════════════════════════════════════════════════
# 8. SAVE RESULTS JSON
# ═══════════════════════════════════════════════════════════════════
results_path = os.path.join(MODEL_DIR, "model_results.json")
with open(results_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  [OK] Results report saved: {results_path}")

# ═══════════════════════════════════════════════════════════════════
# 9. SUMMARY
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  ALL MODELS TRAINED AND SAVED SUCCESSFULLY")
print("=" * 65)
print(f"\n  Models saved in: {MODEL_DIR}")
print("     - score_model.pkl       (Random Forest Regressor)")
print(f"     - attention_model.pkl   ({best_att_name})")
print("     - type_model.pkl        (Random Forest Classifier)")
print("     - scaler.pkl            (StandardScaler)")
print("     - label_encoder.pkl     (LabelEncoder)")
print("     - model_results.json    (Full evaluation report)")
print()
