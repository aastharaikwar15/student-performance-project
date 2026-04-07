"""
generate_data.py
-----------------
Generates a synthetic dataset of 200 student records for the
Student Academic Performance Prediction & Attention Monitoring System.

Features generated:
  - student_id, student_name, student_level
  - previous_performance, attendance_percent
  - class_hours_attended, total_class_hours
  - assignment_completion_percent, internal_marks
  - sleep_hours, screen_time_hours

Engineered features:
  - study_score
  - current_performance_index (CPI)
  - final_academic_index (FAI)

Target variables:
  - final_score
  - needs_attention (binary)
  - student_type (multi-class)
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)

NUM_STUDENTS = 200

# ── Indian student names ────────────────────────────────────────────
first_names = [
    "Aarav", "Aditi", "Aditya", "Akshay", "Ananya", "Anjali", "Arjun",
    "Aryan", "Bhavya", "Charvi", "Daksh", "Deepika", "Dev", "Diya",
    "Esha", "Gaurav", "Harini", "Harsh", "Ishaan", "Isha", "Jatin",
    "Kavya", "Kiran", "Krishna", "Lakshmi", "Manav", "Meera", "Mohit",
    "Mrunal", "Nandini", "Neha", "Nikhil", "Nisha", "Omkar", "Pallavi",
    "Pooja", "Pranav", "Priya", "Rahul", "Rishi", "Ritika", "Rohan",
    "Roshni", "Sahil", "Sakshi", "Samar", "Sanvi", "Shreya", "Siddharth",
    "Simran", "Sneha", "Suhani", "Tanvi", "Tara", "Utkarsh", "Varun",
    "Vedant", "Vidya", "Vihan", "Yash", "Zara", "Arnav", "Avni",
    "Chirag", "Divya", "Fatima", "Ganesh", "Hema", "Ishan", "Jaya",
    "Kartik", "Lavanya", "Madhav", "Navya", "Om", "Pari", "Raghav",
    "Saanvi", "Tanmay", "Uma", "Vivek", "Arun", "Bhumi", "Chetan",
    "Dhruv", "Ekta", "Farhan", "Gauri", "Himanshu", "Ira", "Jai",
    "Kiara", "Lalit", "Mira", "Nakul", "Ojas", "Prachi", "Reyansh",
    "Sanya", "Trisha", "Uday",
]

last_names = [
    "Sharma", "Patel", "Singh", "Kumar", "Gupta", "Reddy", "Joshi",
    "Mehta", "Shah", "Verma", "Iyer", "Nair", "Rao", "Desai",
    "Mukherjee", "Chatterjee", "Pillai", "Mishra", "Pandey", "Agarwal",
    "Bhat", "Kulkarni", "Thakur", "Sinha", "Chopra", "Kaur", "Malhotra",
    "Menon", "Saxena", "Banerjee", "Das", "Kapoor", "Rathore", "Tiwari",
    "Chauhan", "Deshpande", "Naidu", "Hegde", "Bhatt", "Jain",
]

# Generate unique names
names = []
used = set()
for _ in range(NUM_STUDENTS):
    while True:
        fn = np.random.choice(first_names)
        ln = np.random.choice(last_names)
        full = f"{fn} {ln}"
        if full not in used:
            used.add(full)
            names.append(full)
            break

# ── Input features ──────────────────────────────────────────────────
student_ids = [f"STU{str(i+1).zfill(3)}" for i in range(NUM_STUDENTS)]
student_levels = np.random.choice(["School", "College"], NUM_STUDENTS, p=[0.4, 0.6])

# Create a hidden "aptitude" factor that drives correlations between features
# This makes the data more realistic — good students tend to be good across metrics
aptitude = np.random.normal(0, 1, NUM_STUDENTS)

# Previous performance: correlated with aptitude, bell-curve centred ~62, clipped 15-100
previous_performance = np.clip(62 + 18 * aptitude + np.random.normal(0, 8, NUM_STUDENTS), 15, 100).round(1)

# Attendance 40-100: correlated with aptitude
attendance_percent = np.clip(72 + 12 * aptitude + np.random.normal(0, 7, NUM_STUDENTS), 40, 100).round(1)

# Total class hours 80-200
total_class_hours = np.random.randint(80, 201, NUM_STUDENTS).astype(float)

# Class hours attended (fraction of total, correlated with attendance)
attend_frac = attendance_percent / 100
noise = np.clip(np.random.normal(0, 0.04, NUM_STUDENTS), -0.10, 0.10)
class_hours_attended = np.clip(
    (attend_frac + noise) * total_class_hours, 20, total_class_hours
).round(0)

# Assignment completion 20-100: correlated with aptitude
assignment_completion_percent = np.clip(
    65 + 16 * aptitude + np.random.normal(0, 8, NUM_STUDENTS), 20, 100
).round(1)

# Internal marks 10-100: correlated with aptitude
internal_marks = np.clip(
    58 + 17 * aptitude + np.random.normal(0, 8, NUM_STUDENTS), 10, 100
).round(1)

# Sleep hours 3-10: slightly correlated (good students sleep better)
sleep_hours = np.clip(
    6.5 + 0.5 * aptitude + np.random.normal(0, 1.2, NUM_STUDENTS), 3, 10
).round(1)

# Screen time 1-12: slightly inversely correlated
screen_time_hours = np.clip(
    5 - 0.6 * aptitude + np.random.normal(0, 2, NUM_STUDENTS), 1, 12
).round(1)

# ── Engineered features ─────────────────────────────────────────────
study_score = (class_hours_attended / total_class_hours * 100).round(2)

current_performance_index = (
    (attendance_percent + study_score + assignment_completion_percent + internal_marks) / 4
).round(2)

final_academic_index = (
    0.5 * previous_performance + 0.5 * current_performance_index
).round(2)

# ── Target variables ────────────────────────────────────────────────
# final_score: FAI + small realistic noise
final_score = np.clip(
    final_academic_index + np.random.normal(0, 3.5, NUM_STUDENTS), 0, 100
).round(1)

# needs_attention: 1 if FAI < 50
needs_attention = (final_academic_index < 50).astype(int)

# student_type
def classify_student(fai):
    if fai >= 85:
        return "High Performer"
    elif fai >= 65:
        return "Consistent"
    elif fai >= 50:
        return "At Risk"
    else:
        return "Critical"

student_type = np.array([classify_student(f) for f in final_academic_index])

# ── Build DataFrame ─────────────────────────────────────────────────
df = pd.DataFrame({
    "student_id": student_ids,
    "student_name": names,
    "student_level": student_levels,
    "previous_performance": previous_performance,
    "attendance_percent": attendance_percent,
    "class_hours_attended": class_hours_attended,
    "total_class_hours": total_class_hours,
    "assignment_completion_percent": assignment_completion_percent,
    "internal_marks": internal_marks,
    "sleep_hours": sleep_hours,
    "screen_time_hours": screen_time_hours,
    "study_score": study_score,
    "current_performance_index": current_performance_index,
    "final_academic_index": final_academic_index,
    "final_score": final_score,
    "needs_attention": needs_attention,
    "student_type": student_type,
})

# ── Introduce ~3 % missing values in optional columns ───────────────
for col in ["sleep_hours", "screen_time_hours"]:
    mask = np.random.rand(NUM_STUDENTS) < 0.03
    df.loc[mask, col] = np.nan

# ── Save ─────────────────────────────────────────────────────────────
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "student_data.csv")
df.to_csv(out_path, index=False)

print(f"[OK] Dataset saved to {out_path}")
print(f"     Shape : {df.shape}")
print(f"     Columns: {list(df.columns)}")
print(f"\n[STATS] Student Type Distribution:")
print(df["student_type"].value_counts().to_string())
print(f"\n[STATS] Needs Attention: {needs_attention.sum()} / {NUM_STUDENTS}")
print(f"[STATS] Average FAI: {final_academic_index.mean():.2f}")
