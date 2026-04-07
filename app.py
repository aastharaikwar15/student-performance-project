"""
app.py
-------
Streamlit Teacher Dashboard for the Student Academic Performance
Prediction & Attention Monitoring System.

This is a TEACHER-ONLY dashboard. It shows:
  1. Overview    — Class-level KPIs, distributions, scatter plots
  2. Students    — Full student directory with individual drill-down
  3. Insights    — Correlation heatmap, feature importance, distributions
  4. Model Results — All 3 trained model evaluation metrics, confusion matrices, comparisons
  5. Predict     — Evaluate a new/existing student with AI predictions + recommendations
"""

import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
import streamlit as st
import joblib

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Teacher Dashboard — Student Performance Monitor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "student_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_PATH = os.path.join(MODEL_DIR, "model_results.json")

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

FEATURE_LABELS = {
    "student_level_encoded": "Student Level",
    "previous_performance": "Previous Performance",
    "attendance_percent": "Attendance %",
    "study_score": "Study Score",
    "assignment_completion_percent": "Assignment Completion %",
    "internal_marks": "Internal Marks",
    "sleep_hours": "Sleep Hours",
    "screen_time_hours": "Screen Time (hrs)",
}

# ═══════════════════════════════════════════════════════════════════
# CUSTOM CSS — Clean academic theme
# ═══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    /* ── Global ─────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1rem;
    }

    /* ── Sidebar ────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b 0%, #312e81 50%, #3730a3 100%);
    }

    [data-testid="stSidebar"] * {
        color: #e0e7ff !important;
    }

    [data-testid="stSidebar"] .stRadio label {
        font-size: 1.05rem;
        padding: 0.5rem 0;
    }

    /* ── KPI Cards ──────────────────────────────────────── */
    .kpi-card {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        transition: transform 0.2s, box-shadow 0.2s;
    }

    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99,102,241,0.12);
    }

    .kpi-value {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0.25rem 0;
    }

    .kpi-label {
        font-size: 0.85rem;
        font-weight: 500;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .kpi-icon {
        font-size: 1.8rem;
        margin-bottom: 0.25rem;
    }

    /* ── Status Badges ──────────────────────────────────── */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }

    .badge-high       { background: #dcfce7; color: #166534; }
    .badge-consistent { background: #dbeafe; color: #1e40af; }
    .badge-atrisk     { background: #fef3c7; color: #92400e; }
    .badge-critical   { background: #fee2e2; color: #991b1b; }

    /* ── Section header ─────────────────────────────────── */
    .section-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 0.75rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e0e7ff;
    }

    /* ── Prediction result card ─────────────────────────── */
    .pred-card {
        background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
        border: 1px solid #c7d2fe;
        border-radius: 16px;
        padding: 1.8rem;
        text-align: center;
    }

    .pred-value {
        font-size: 2.6rem;
        font-weight: 700;
        color: #4338ca;
    }

    .pred-label {
        font-size: 0.9rem;
        color: #6366f1;
        font-weight: 500;
        margin-top: 0.3rem;
    }

    /* ── Metric card for model results ──────────────────── */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }

    .metric-card-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #4f46e5;
    }

    .metric-card-label {
        font-size: 0.8rem;
        color: #64748b;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-top: 0.2rem;
    }

    /* ── Page title ──────────────────────────────────────── */
    .page-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.25rem;
    }

    .page-subtitle {
        font-size: 1rem;
        color: #64748b;
        margin-bottom: 1.5rem;
    }

    /* ── Hide default header ─────────────────────────── */
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* ── Divider ─────────────────────────────────────── */
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #c7d2fe, transparent);
        margin: 1.5rem 0;
    }

    /* ── Attention table styling ──────────────────────── */
    .attention-alert {
        background: linear-gradient(135deg, #fef2f2, #fee2e2);
        border: 1px solid #fecaca;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin-bottom: 0.5rem;
    }

    .ok-alert {
        background: linear-gradient(135deg, #f0fdf4, #dcfce7);
        border: 1px solid #bbf7d0;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# LOAD DATA & MODELS  (cached)
# ═══════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    for col in ["sleep_hours", "screen_time_hours"]:
        df[col] = df[col].fillna(df[col].median())
    df["student_level_encoded"] = df["student_level"].map({"School": 0, "College": 1})
    return df


@st.cache_resource
def load_models():
    score_model = joblib.load(os.path.join(MODEL_DIR, "score_model.pkl"))
    attention_model = joblib.load(os.path.join(MODEL_DIR, "attention_model.pkl"))
    type_model = joblib.load(os.path.join(MODEL_DIR, "type_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    return score_model, attention_model, type_model, scaler, label_encoder


@st.cache_data
def load_results():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r") as f:
            return json.load(f)
    return None


df = load_data()
score_model, attention_model, type_model, scaler, label_encoder = load_models()
model_results = load_results()


# ═══════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════
def badge_html(student_type: str) -> str:
    cls_map = {
        "High Performer": "badge-high",
        "Consistent": "badge-consistent",
        "At Risk": "badge-atrisk",
        "Critical": "badge-critical",
    }
    cls = cls_map.get(student_type, "badge-consistent")
    return f'<span class="badge {cls}">{student_type}</span>'


def kpi_card(icon, value, label):
    return f"""
    <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
    </div>
    """


def metric_card(value, label):
    return f"""
    <div class="metric-card">
        <div class="metric-card-value">{value}</div>
        <div class="metric-card-label">{label}</div>
    </div>
    """


def type_color(t):
    colors = {
        "High Performer": "#22c55e",
        "Consistent": "#3b82f6",
        "At Risk": "#f59e0b",
        "Critical": "#ef4444",
    }
    return colors.get(t, "#6366f1")


TYPE_COLOR_MAP = {
    "High Performer": "#22c55e",
    "Consistent": "#3b82f6",
    "At Risk": "#f59e0b",
    "Critical": "#ef4444",
}


# ═══════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎓 Teacher Dashboard")
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["📊 Overview", "👥 Students", "🔍 Insights", "🤖 Model Results", "🎯 Predict"],
        label_visibility="collapsed",
    )

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # Quick class stats in sidebar
    total_students = len(df)
    attention_count = int(df["needs_attention"].sum())
    critical_count = int((df["student_type"] == "Critical").sum())

    st.markdown(f"**Total Students:** {total_students}")
    st.markdown(f"**School:** {(df['student_level'] == 'School').sum()}")
    st.markdown(f"**College:** {(df['student_level'] == 'College').sum()}")
    st.markdown(f"**⚠️ Need Attention:** {attention_count}")
    st.markdown(f"**🚨 Critical:** {critical_count}")

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:0.75rem; opacity:0.6; margin-top:2rem;'>"
        "Student Academic Performance<br>Prediction & Monitoring System<br>"
        "Teacher Dashboard © 2026</div>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW  (Teacher's class-level view)
# ═══════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown('<div class="page-title">Class Overview Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">'
        "Monitor your class — identify trends, at-risk students, and overall performance"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── KPIs ──
    total = len(df)
    avg_score = df["final_score"].mean()
    attention_pct = df["needs_attention"].mean() * 100
    avg_attendance = df["attendance_percent"].mean()
    avg_assignment = df["assignment_completion_percent"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(kpi_card("👨‍🎓", str(total), "Total Students"), unsafe_allow_html=True)
    c2.markdown(kpi_card("📝", f"{avg_score:.1f}", "Avg Final Score"), unsafe_allow_html=True)
    c3.markdown(kpi_card("⚠️", f"{attention_pct:.1f}%", "Need Attention"), unsafe_allow_html=True)
    c4.markdown(kpi_card("📅", f"{avg_attendance:.1f}%", "Avg Attendance"), unsafe_allow_html=True)
    c5.markdown(kpi_card("📋", f"{avg_assignment:.1f}%", "Avg Assignments"), unsafe_allow_html=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # ── Charts Row 1 ──
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Score Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(
            df, x="final_score", nbins=25,
            color_discrete_sequence=["#6366f1"],
            template="plotly_white",
        )
        fig.update_layout(
            xaxis_title="Final Score", yaxis_title="Number of Students",
            margin=dict(l=20, r=20, t=10, b=20),
            height=340,
            bargap=0.08,
        )
        fig.update_traces(marker_line_width=0.5, marker_line_color="#4338ca")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Student Type Distribution</div>', unsafe_allow_html=True)
        type_counts = df["student_type"].value_counts().reset_index()
        type_counts.columns = ["Student Type", "Count"]
        fig = px.pie(
            type_counts, values="Count", names="Student Type",
            color="Student Type",
            color_discrete_map=TYPE_COLOR_MAP,
            hole=0.45,
            template="plotly_white",
        )
        fig.update_layout(margin=dict(l=20, r=20, t=10, b=20), height=340)
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)

    # ── Charts Row 2 ──
    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="section-header">Attendance vs Final Score</div>', unsafe_allow_html=True)
        fig = px.scatter(
            df, x="attendance_percent", y="final_score",
            color="student_type",
            color_discrete_map=TYPE_COLOR_MAP,
            hover_data=["student_name", "student_id"],
            template="plotly_white",
            opacity=0.75,
        )
        fig.update_layout(
            xaxis_title="Attendance %", yaxis_title="Final Score",
            margin=dict(l=20, r=20, t=10, b=20),
            height=380,
            legend=dict(title="Type", orientation="h", y=-0.18),
        )
        fig.update_traces(marker=dict(size=8, line=dict(width=0.5, color="white")))
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Performance by Level</div>', unsafe_allow_html=True)
        fig = px.box(
            df, x="student_level", y="final_score",
            color="student_level",
            color_discrete_map={"School": "#8b5cf6", "College": "#6366f1"},
            template="plotly_white",
        )
        fig.update_layout(
            xaxis_title="Level", yaxis_title="Final Score",
            margin=dict(l=20, r=20, t=10, b=20),
            height=380,
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Students needing attention — teacher alert ──
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">⚠️ Students Needing Immediate Attention</div>', unsafe_allow_html=True)

    at_risk_df = df[df["needs_attention"] == 1].sort_values("final_academic_index")
    if len(at_risk_df) > 0:
        st.warning(f"**{len(at_risk_df)} students** are flagged as needing attention (FAI < 50)")
        display_cols = ["student_id", "student_name", "student_level", "final_score",
                        "attendance_percent", "assignment_completion_percent",
                        "final_academic_index", "student_type"]
        at_risk_display = at_risk_df[display_cols].copy()
        at_risk_display.columns = ["ID", "Name", "Level", "Score", "Attendance %",
                                    "Assignments %", "FAI", "Type"]

        def color_type_bg(val):
            color_map = {
                "High Performer": "background-color: #dcfce7; color: #166534",
                "Consistent": "background-color: #dbeafe; color: #1e40af",
                "At Risk": "background-color: #fef3c7; color: #92400e",
                "Critical": "background-color: #fee2e2; color: #991b1b",
            }
            return color_map.get(val, "")

        styled = at_risk_display.style.map(color_type_bg, subset=["Type"]).format(
            {"Score": "{:.1f}", "Attendance %": "{:.1f}", "Assignments %": "{:.1f}", "FAI": "{:.2f}"}
        )
        st.dataframe(styled, use_container_width=True, height=250)
    else:
        st.success("✅ No students currently flagged as needing attention")


# ═══════════════════════════════════════════════════════════════════
# PAGE 2 — STUDENT DIRECTORY
# ═══════════════════════════════════════════════════════════════════
elif page == "👥 Students":
    st.markdown('<div class="page-title">Student Directory</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">'
        "Browse all students — search, filter, and drill down into individual performance"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Filters ──
    fcol1, fcol2, fcol3 = st.columns([2, 1, 1])
    with fcol1:
        search = st.text_input("🔍 Search by name or ID", placeholder="e.g. Aarav or STU001")
    with fcol2:
        level_filter = st.selectbox("Level", ["All", "School", "College"])
    with fcol3:
        type_filter = st.selectbox("Type", ["All"] + sorted(df["student_type"].unique().tolist()))

    filtered = df.copy()
    if search:
        mask = (
            filtered["student_name"].str.contains(search, case=False, na=False)
            | filtered["student_id"].str.contains(search, case=False, na=False)
        )
        filtered = filtered[mask]
    if level_filter != "All":
        filtered = filtered[filtered["student_level"] == level_filter]
    if type_filter != "All":
        filtered = filtered[filtered["student_type"] == type_filter]

    st.markdown(f"**Showing {len(filtered)} students**")

    # ── Student table ──
    display_df = filtered[
        ["student_id", "student_name", "student_level", "final_score",
         "attendance_percent", "assignment_completion_percent",
         "final_academic_index", "needs_attention", "student_type"]
    ].copy()
    display_df.columns = ["ID", "Name", "Level", "Score", "Attendance %",
                           "Assignments %", "FAI", "Attention", "Type"]
    display_df["Attention"] = display_df["Attention"].map({1: "⚠️ Yes", 0: "✅ No"})
    display_df = display_df.reset_index(drop=True)

    def color_type(val):
        color_map = {
            "High Performer": "background-color: #dcfce7; color: #166534",
            "Consistent": "background-color: #dbeafe; color: #1e40af",
            "At Risk": "background-color: #fef3c7; color: #92400e",
            "Critical": "background-color: #fee2e2; color: #991b1b",
        }
        return color_map.get(val, "")

    styled = display_df.style.map(color_type, subset=["Type"]).format(
        {"Score": "{:.1f}", "Attendance %": "{:.1f}", "Assignments %": "{:.1f}", "FAI": "{:.2f}"}
    )
    st.dataframe(styled, use_container_width=True, height=350)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # ── Individual student drill-down ──
    st.markdown('<div class="section-header">📋 Individual Student Analytics</div>', unsafe_allow_html=True)

    student_names_list = filtered["student_name"].tolist()
    if student_names_list:
        selected_name = st.selectbox(
            "Select a student to view detailed analytics",
            student_names_list,
            index=0,
        )

        stu = filtered[filtered["student_name"] == selected_name].iloc[0]

        # ── Detail cards row ──
        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.markdown(kpi_card("🆔", stu["student_id"], "Student ID"), unsafe_allow_html=True)
        dc2.markdown(kpi_card("🏫", stu["student_level"], "Level"), unsafe_allow_html=True)
        dc3.markdown(kpi_card("📝", f'{stu["final_score"]:.1f}', "Final Score"), unsafe_allow_html=True)
        badge = badge_html(stu["student_type"])
        dc4.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-icon">🏷️</div>
                <div style="margin: 0.5rem 0;">{badge}</div>
                <div class="kpi-label">Student Type</div>
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown("")

        # ── Radar chart + metrics ──
        rc1, rc2 = st.columns([3, 2])

        with rc1:
            categories = [
                "Previous Perf.", "Attendance", "Study Score",
                "Assignments", "Internal Marks",
            ]
            values = [
                stu["previous_performance"],
                stu["attendance_percent"],
                stu["study_score"],
                stu["assignment_completion_percent"],
                stu["internal_marks"],
            ]
            categories_r = categories + [categories[0]]
            values_r = values + [values[0]]

            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=values_r,
                theta=categories_r,
                fill="toself",
                fillcolor="rgba(99, 102, 241, 0.15)",
                line=dict(color="#6366f1", width=2.5),
                marker=dict(size=6, color="#4f46e5"),
                name=selected_name,
            ))
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=10)),
                    angularaxis=dict(tickfont=dict(size=11)),
                ),
                showlegend=False,
                margin=dict(l=60, r=60, t=30, b=30),
                height=360,
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

        with rc2:
            st.markdown("**📊 Detailed Metrics**")
            metrics = {
                "Previous Performance": f'{stu["previous_performance"]:.1f}',
                "Attendance %": f'{stu["attendance_percent"]:.1f}',
                "Study Score": f'{stu["study_score"]:.1f}',
                "Assignment Completion": f'{stu["assignment_completion_percent"]:.1f}%',
                "Internal Marks": f'{stu["internal_marks"]:.1f}',
                "Sleep Hours": f'{stu["sleep_hours"]:.1f}',
                "Screen Time": f'{stu["screen_time_hours"]:.1f} hrs',
                "CPI": f'{stu["current_performance_index"]:.2f}',
                "FAI": f'{stu["final_academic_index"]:.2f}',
            }
            for label, val in metrics.items():
                st.markdown(f"**{label}:** {val}")

            if stu["needs_attention"] == 1:
                st.warning("⚠️ This student **needs attention**")
            else:
                st.success("✅ This student is performing well")

            # Teacher recommendation
            st.markdown("---")
            st.markdown("**💡 Teacher Recommendation:**")
            if stu["student_type"] == "Critical":
                st.error(
                    "🚨 Immediate intervention required. Schedule a meeting with the student "
                    "and parents. Consider assigning a mentor and extra tutoring sessions."
                )
            elif stu["student_type"] == "At Risk":
                st.warning(
                    "⚠️ Monitor closely. Check assignment submissions weekly. "
                    "Encourage improved attendance and provide academic support."
                )
            elif stu["student_type"] == "Consistent":
                st.info(
                    "📘 Student is on track. Encourage participation in extracurriculars "
                    "and guide towards areas of improvement for higher performance."
                )
            else:
                st.success(
                    "🌟 Excellent performance. Consider nominating for academic awards "
                    "or leadership roles. Encourage peer mentoring."
                )
    else:
        st.info("No students match your search criteria.")


# ═══════════════════════════════════════════════════════════════════
# PAGE 3 — INSIGHTS
# ═══════════════════════════════════════════════════════════════════
elif page == "🔍 Insights":
    st.markdown('<div class="page-title">Data Insights</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">'
        "Explore correlations, feature importance, and data distributions"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Correlation Heatmap ──
    st.markdown('<div class="section-header">Correlation Heatmap</div>', unsafe_allow_html=True)
    corr_cols = [
        "previous_performance", "attendance_percent", "study_score",
        "assignment_completion_percent", "internal_marks",
        "sleep_hours", "screen_time_hours",
        "current_performance_index", "final_academic_index", "final_score",
    ]
    corr = df[corr_cols].corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto",
        template="plotly_white",
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=20, b=20),
        height=520,
        coloraxis_colorbar=dict(title="Correlation"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # ── Feature Importance ──
    col_i1, col_i2 = st.columns(2)

    with col_i1:
        st.markdown('<div class="section-header">Feature Importance (Score Model)</div>', unsafe_allow_html=True)
        importances = score_model.feature_importances_
        feat_imp = pd.DataFrame({
            "Feature": [FEATURE_LABELS.get(f, f) for f in FEATURES],
            "Importance": importances,
        }).sort_values("Importance", ascending=True)

        fig = px.bar(
            feat_imp, x="Importance", y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#c7d2fe", "#4f46e5"],
            template="plotly_white",
        )
        fig.update_layout(
            margin=dict(l=20, r=20, t=10, b=20),
            height=380,
            showlegend=False,
            coloraxis_showscale=False,
            yaxis_title="",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_i2:
        st.markdown('<div class="section-header">Assignment Completion Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(
            df, x="assignment_completion_percent",
            nbins=20,
            color_discrete_sequence=["#8b5cf6"],
            template="plotly_white",
        )
        fig.update_layout(
            xaxis_title="Assignment Completion %", yaxis_title="Count",
            margin=dict(l=20, r=20, t=10, b=20),
            height=380,
            bargap=0.08,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # ── More insights row ──
    col_i3, col_i4 = st.columns(2)

    with col_i3:
        st.markdown('<div class="section-header">School vs College Performance</div>', unsafe_allow_html=True)
        fig = px.violin(
            df, x="student_level", y="final_score",
            color="student_level",
            color_discrete_map={"School": "#a78bfa", "College": "#6366f1"},
            box=True, points="all",
            template="plotly_white",
        )
        fig.update_layout(
            xaxis_title="Level", yaxis_title="Final Score",
            margin=dict(l=20, r=20, t=10, b=20),
            height=380,
            showlegend=False,
        )
        fig.update_traces(marker=dict(size=3, opacity=0.4))
        st.plotly_chart(fig, use_container_width=True)

    with col_i4:
        st.markdown('<div class="section-header">Internal Marks vs Final Score</div>', unsafe_allow_html=True)
        fig = px.scatter(
            df, x="internal_marks", y="final_score",
            color="student_type",
            color_discrete_map=TYPE_COLOR_MAP,
            trendline="ols",
            template="plotly_white",
            opacity=0.7,
        )
        fig.update_layout(
            xaxis_title="Internal Marks", yaxis_title="Final Score",
            margin=dict(l=20, r=20, t=10, b=20),
            height=380,
            legend=dict(title="Type", orientation="h", y=-0.18),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # ── Needs Attention Breakdown ──
    st.markdown('<div class="section-header">Attention Distribution by Student Type</div>', unsafe_allow_html=True)
    att_df = df.groupby("student_type")["needs_attention"].agg(["sum", "count"]).reset_index()
    att_df.columns = ["Student Type", "Needs Attention", "Total"]
    att_df["OK"] = att_df["Total"] - att_df["Needs Attention"]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=att_df["Student Type"], y=att_df["OK"],
        name="No Attention Needed",
        marker_color="#a5b4fc",
    ))
    fig.add_trace(go.Bar(
        x=att_df["Student Type"], y=att_df["Needs Attention"],
        name="Needs Attention",
        marker_color="#ef4444",
    ))
    fig.update_layout(
        barmode="stack",
        template="plotly_white",
        margin=dict(l=20, r=20, t=10, b=20),
        height=340,
        legend=dict(orientation="h", y=-0.15),
        xaxis_title="", yaxis_title="Count",
    )
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE 4 — MODEL RESULTS  (Teacher sees AI model performance)
# ═══════════════════════════════════════════════════════════════════
elif page == "🤖 Model Results":
    st.markdown('<div class="page-title">AI Model Training Results</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">'
        "Complete evaluation of all 3 trained ML models — metrics, comparisons, and confusion matrices"
        "</div>",
        unsafe_allow_html=True,
    )

    if model_results is None:
        st.error("Model results file not found. Please run train_models.py first.")
    else:
        # ── Dataset info ──
        ds = model_results["dataset_info"]
        st.markdown('<div class="section-header">📂 Dataset & Training Info</div>', unsafe_allow_html=True)
        di1, di2, di3, di4 = st.columns(4)
        di1.markdown(metric_card(ds["total_records"], "Total Records"), unsafe_allow_html=True)
        di2.markdown(metric_card(ds["train_size"], "Training Set"), unsafe_allow_html=True)
        di3.markdown(metric_card(ds["test_size"], "Test Set"), unsafe_allow_html=True)
        di4.markdown(metric_card(ds["num_features"], "Features Used"), unsafe_allow_html=True)

        st.markdown("")
        with st.expander("📋 Features Used for Training"):
            for f in ds["features_used"]:
                st.markdown(f"- **{FEATURE_LABELS.get(f, f)}** (`{f}`)")

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # ════════════════════════════════════════════════════════
        # MODEL 1 — Score Prediction (Regression)
        # ════════════════════════════════════════════════════════
        st.markdown('<div class="section-header">📈 Model 1 — Final Score Prediction (Regression)</div>', unsafe_allow_html=True)

        m1 = model_results["models"]["score_prediction"]

        # Comparison table
        st.markdown("**Model Comparison:**")
        comp_df = pd.DataFrame({
            "Metric": ["R² Score", "MAE", "RMSE", "CV R² Mean", "CV R² Std"],
            m1["primary"]["name"]: [
                m1["primary"]["r2_score"], m1["primary"]["mae"], m1["primary"]["rmse"],
                m1["primary"]["cv_r2_mean"], m1["primary"]["cv_r2_std"],
            ],
            m1["comparison"]["name"]: [
                m1["comparison"]["r2_score"], m1["comparison"]["mae"], m1["comparison"]["rmse"],
                m1["comparison"]["cv_r2_mean"], m1["comparison"]["cv_r2_std"],
            ],
        })
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.success(f"✅ **Selected Model:** {m1['primary_model']} (better R² and generalization)")

        # Metrics cards
        m1c1, m1c2, m1c3, m1c4 = st.columns(4)
        m1c1.markdown(metric_card(m1["primary"]["r2_score"], "R² Score"), unsafe_allow_html=True)
        m1c2.markdown(metric_card(m1["primary"]["mae"], "MAE"), unsafe_allow_html=True)
        m1c3.markdown(metric_card(m1["primary"]["rmse"], "RMSE"), unsafe_allow_html=True)
        m1c4.markdown(metric_card(f'{m1["primary"]["cv_r2_mean"]}', "CV R² (5-fold)"), unsafe_allow_html=True)

        st.markdown("")

        # Actual vs Predicted scatter
        m1_col1, m1_col2 = st.columns(2)
        with m1_col1:
            st.markdown("**Actual vs Predicted (Random Forest)**")
            avp_df = pd.DataFrame({
                "Actual": m1["actual_vs_predicted"]["actual"],
                "Predicted": m1["actual_vs_predicted"]["predicted_rf"],
            })
            fig = px.scatter(
                avp_df, x="Actual", y="Predicted",
                color_discrete_sequence=["#6366f1"],
                template="plotly_white",
                opacity=0.7,
            )
            # Add perfect prediction line
            min_val = min(avp_df["Actual"].min(), avp_df["Predicted"].min())
            max_val = max(avp_df["Actual"].max(), avp_df["Predicted"].max())
            fig.add_trace(go.Scatter(
                x=[min_val, max_val], y=[min_val, max_val],
                mode="lines", line=dict(color="#ef4444", dash="dash", width=2),
                name="Perfect Prediction",
            ))
            fig.update_layout(
                margin=dict(l=20, r=20, t=10, b=20),
                height=350,
                legend=dict(orientation="h", y=-0.15),
            )
            st.plotly_chart(fig, use_container_width=True)

        with m1_col2:
            st.markdown("**Prediction Error Distribution**")
            errors = np.array(m1["actual_vs_predicted"]["actual"]) - np.array(m1["actual_vs_predicted"]["predicted_rf"])
            error_df = pd.DataFrame({"Error": errors})
            fig = px.histogram(
                error_df, x="Error", nbins=20,
                color_discrete_sequence=["#8b5cf6"],
                template="plotly_white",
            )
            fig.update_layout(
                xaxis_title="Prediction Error (Actual - Predicted)",
                yaxis_title="Count",
                margin=dict(l=20, r=20, t=10, b=20),
                height=350,
                bargap=0.08,
            )
            st.plotly_chart(fig, use_container_width=True)

        # Feature importance
        with st.expander("🔍 Feature Importance (Score Model)"):
            fi = m1["feature_importance"]
            fi_df = pd.DataFrame({
                "Feature": [FEATURE_LABELS.get(k, k) for k in fi.keys()],
                "Importance": list(fi.values()),
            }).sort_values("Importance", ascending=True)

            fig = px.bar(
                fi_df, x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale=["#c7d2fe", "#4f46e5"],
                template="plotly_white",
            )
            fig.update_layout(
                margin=dict(l=20, r=20, t=10, b=20), height=350,
                showlegend=False, coloraxis_showscale=False, yaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # ════════════════════════════════════════════════════════
        # MODEL 2 — Needs Attention (Binary Classification)
        # ════════════════════════════════════════════════════════
        st.markdown('<div class="section-header">🔔 Model 2 — Needs Attention (Binary Classification)</div>', unsafe_allow_html=True)

        m2 = model_results["models"]["needs_attention"]

        st.markdown("**Model Comparison:**")
        comp2_df = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "CV Accuracy Mean"],
            "Logistic Regression": [
                m2["logistic_regression"]["accuracy"],
                m2["logistic_regression"]["precision"],
                m2["logistic_regression"]["recall"],
                m2["logistic_regression"]["f1"],
                m2["logistic_regression"]["cv_accuracy_mean"],
            ],
            "Decision Tree": [
                m2["decision_tree"]["accuracy"],
                m2["decision_tree"]["precision"],
                m2["decision_tree"]["recall"],
                m2["decision_tree"]["f1"],
                m2["decision_tree"]["cv_accuracy_mean"],
            ],
        })
        st.dataframe(comp2_df, use_container_width=True, hide_index=True)

        st.success(f"✅ **Selected Model:** {m2['selected_model']}")

        # Best model metrics
        best_m2_key = "logistic_regression" if m2["selected_model"] == "Logistic Regression" else "decision_tree"
        best_m2 = m2[best_m2_key]

        m2c1, m2c2, m2c3, m2c4 = st.columns(4)
        m2c1.markdown(metric_card(f'{best_m2["accuracy"]:.2%}', "Accuracy"), unsafe_allow_html=True)
        m2c2.markdown(metric_card(f'{best_m2["precision"]:.2%}', "Precision"), unsafe_allow_html=True)
        m2c3.markdown(metric_card(f'{best_m2["recall"]:.2%}', "Recall"), unsafe_allow_html=True)
        m2c4.markdown(metric_card(f'{best_m2["f1"]:.2%}', "F1 Score"), unsafe_allow_html=True)

        st.markdown("")

        # Confusion Matrix
        st.markdown("**Confusion Matrix:**")
        cm2 = np.array(m2["confusion_matrix"])
        cm2_labels = m2["labels"]

        fig = px.imshow(
            cm2,
            text_auto=True,
            x=cm2_labels, y=cm2_labels,
            color_continuous_scale=["#e0e7ff", "#4f46e5"],
            template="plotly_white",
        )
        fig.update_layout(
            xaxis_title="Predicted", yaxis_title="Actual",
            margin=dict(l=20, r=20, t=20, b=20),
            height=350,
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # ════════════════════════════════════════════════════════
        # MODEL 3 — Student Type (Multi-Class Classification)
        # ════════════════════════════════════════════════════════
        st.markdown('<div class="section-header">🏷️ Model 3 — Student Type (Multi-Class Classification)</div>', unsafe_allow_html=True)

        m3 = model_results["models"]["student_type"]

        m3c1, m3c2, m3c3 = st.columns(3)
        m3c1.markdown(metric_card(f'{m3["accuracy"]:.2%}', "Overall Accuracy"), unsafe_allow_html=True)
        m3c2.markdown(metric_card(f'{m3["cv_accuracy_mean"]:.2%}', "CV Accuracy (5-fold)"), unsafe_allow_html=True)
        m3c3.markdown(metric_card(m3["model"], "Model Used"), unsafe_allow_html=True)

        st.markdown("")

        # Per-class metrics
        st.markdown("**Per-Class Metrics:**")
        class_rows = []
        for cls_name, cls_data in m3["class_metrics"].items():
            class_rows.append({
                "Class": cls_name,
                "Precision": cls_data["precision"],
                "Recall": cls_data["recall"],
                "F1 Score": cls_data["f1_score"],
                "Support": cls_data["support"],
            })
        class_df = pd.DataFrame(class_rows)
        st.dataframe(class_df, use_container_width=True, hide_index=True)

        # Confusion Matrix
        m3_col1, m3_col2 = st.columns(2)

        with m3_col1:
            st.markdown("**Confusion Matrix:**")
            cm3 = np.array(m3["confusion_matrix"])
            cm3_labels = m3["class_labels"]

            fig = px.imshow(
                cm3,
                text_auto=True,
                x=cm3_labels, y=cm3_labels,
                color_continuous_scale=["#e0e7ff", "#4f46e5"],
                template="plotly_white",
            )
            fig.update_layout(
                xaxis_title="Predicted", yaxis_title="Actual",
                margin=dict(l=20, r=20, t=20, b=20),
                height=380,
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        with m3_col2:
            st.markdown("**Feature Importance (Type Model):**")
            fi3 = m3["feature_importance"]
            fi3_df = pd.DataFrame({
                "Feature": [FEATURE_LABELS.get(k, k) for k in fi3.keys()],
                "Importance": list(fi3.values()),
            }).sort_values("Importance", ascending=True)

            fig = px.bar(
                fi3_df, x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale=["#fde68a", "#f59e0b"],
                template="plotly_white",
            )
            fig.update_layout(
                margin=dict(l=20, r=20, t=10, b=20), height=380,
                showlegend=False, coloraxis_showscale=False, yaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE 5 — PREDICT  (Teacher evaluates a new student)
# ═══════════════════════════════════════════════════════════════════
elif page == "🎯 Predict":
    st.markdown('<div class="page-title">Evaluate a Student</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">'
        "Enter student details to get AI-powered predictions and teacher recommendations"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        st.markdown("### 📝 Student Information")
        fc1, fc2 = st.columns(2)

        with fc1:
            p_level = st.selectbox("Student Level", ["School", "College"])
            p_prev = st.slider("Previous Performance", 0.0, 100.0, 60.0, 0.5)
            p_attendance = st.slider("Attendance %", 0.0, 100.0, 72.0, 0.5)
            p_class_hrs = st.number_input("Class Hours Attended", 0, 200, 100)
            p_total_hrs = st.number_input("Total Class Hours", 1, 300, 150)

        with fc2:
            p_assignment = st.slider("Assignment Completion %", 0.0, 100.0, 65.0, 0.5)
            p_internal = st.slider("Internal Marks", 0.0, 100.0, 55.0, 0.5)
            p_sleep = st.slider("Sleep Hours", 3.0, 10.0, 6.5, 0.5)
            p_screen = st.slider("Screen Time (hrs)", 1.0, 12.0, 5.0, 0.5)

        submitted = st.form_submit_button("🔮  Get Predictions", use_container_width=True)

    if submitted:
        # Calculate engineered features
        p_study_score = (p_class_hrs / max(p_total_hrs, 1)) * 100
        p_level_encoded = 0 if p_level == "School" else 1

        input_array = np.array([[
            p_level_encoded, p_prev, p_attendance, p_study_score,
            p_assignment, p_internal, p_sleep, p_screen,
        ]])
        input_scaled = scaler.transform(input_array)

        # Predictions
        pred_score = score_model.predict(input_scaled)[0]
        pred_attention = attention_model.predict(input_scaled)[0]
        pred_type_encoded = type_model.predict(input_scaled)[0]
        pred_type = label_encoder.inverse_transform([pred_type_encoded])[0]

        # Display computed features
        cpi = (p_attendance + p_study_score + p_assignment + p_internal) / 4
        fai = 0.5 * p_prev + 0.5 * cpi

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
        st.markdown("### 🧮 Computed Academic Indices")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Study Score", f"{p_study_score:.1f}")
        mc2.metric("Current Performance Index", f"{cpi:.2f}")
        mc3.metric("Final Academic Index", f"{fai:.2f}")

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
        st.markdown("### 🎯 AI Prediction Results")

        rc1, rc2, rc3 = st.columns(3)

        with rc1:
            st.markdown(
                f"""<div class="pred-card">
                    <div class="pred-label">Predicted Final Score</div>
                    <div class="pred-value">{pred_score:.1f}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        with rc2:
            if pred_attention == 1:
                att_text = "⚠️ Yes"
                att_color = "#ef4444"
            else:
                att_text = "✅ No"
                att_color = "#22c55e"
            st.markdown(
                f"""<div class="pred-card">
                    <div class="pred-label">Needs Attention?</div>
                    <div class="pred-value" style="-webkit-text-fill-color: {att_color};">{att_text}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        with rc3:
            badge = badge_html(pred_type)
            st.markdown(
                f"""<div class="pred-card">
                    <div class="pred-label">Student Type</div>
                    <div style="margin-top: 0.75rem; font-size: 1.5rem;">{badge}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        # ── Radar chart for predicted student ──
        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
        st.markdown("### 📊 Performance Profile")

        categories = ["Prev. Perf.", "Attendance", "Study Score", "Assignments", "Internal"]
        values = [p_prev, p_attendance, p_study_score, p_assignment, p_internal]
        categories_r = categories + [categories[0]]
        values_r = values + [values[0]]

        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=values_r,
            theta=categories_r,
            fill="toself",
            fillcolor="rgba(99, 102, 241, 0.15)",
            line=dict(color="#6366f1", width=2.5),
            marker=dict(size=7, color="#4f46e5"),
        ))
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100]),
            ),
            showlegend=False,
            margin=dict(l=80, r=80, t=30, b=30),
            height=400,
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Teacher Recommendation ──
        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
        st.markdown("### 💡 Teacher Recommendation")

        if pred_type == "High Performer":
            st.success(
                "🌟 **High Performer** — This student demonstrates excellent academic performance. "
                "Consider nominating for academic awards, encouraging peer mentoring, "
                "and providing advanced learning opportunities."
            )
        elif pred_type == "Consistent":
            st.info(
                "📘 **Consistent** — This student maintains steady academic performance. "
                "Focus guidance on weaker areas to help push into the High Performer category. "
                "Encourage participation in academic competitions."
            )
        elif pred_type == "At Risk":
            st.warning(
                "⚠️ **At Risk** — This student shows signs of academic struggle. "
                "**Recommended actions:** increase attendance monitoring, provide assignment deadline reminders, "
                "schedule regular check-ins, and consider additional tutoring support."
            )
        else:
            st.error(
                "🚨 **Critical** — This student is at serious academic risk. "
                "**Urgent actions required:** schedule parent-teacher meeting, assign dedicated mentor, "
                "provide intensive tutoring sessions, monitor progress weekly, "
                "and consider counselling support."
            )

        # Specific weak areas
        st.markdown("---")
        st.markdown("**📋 Area-wise Assessment:**")
        weak_areas = []
        if p_attendance < 60:
            weak_areas.append("🔴 **Attendance** is critically low — needs immediate improvement")
        elif p_attendance < 75:
            weak_areas.append("🟡 **Attendance** is below average — encourage regular attendance")

        if p_assignment < 50:
            weak_areas.append("🔴 **Assignment completion** is very low — follow up on pending work")
        elif p_assignment < 70:
            weak_areas.append("🟡 **Assignment completion** needs improvement")

        if p_internal < 40:
            weak_areas.append("🔴 **Internal marks** are critically low — recommend extra classes")
        elif p_internal < 55:
            weak_areas.append("🟡 **Internal marks** are below average")

        if p_prev < 50:
            weak_areas.append("🟡 **Previous performance** was weak — ongoing support needed")

        if p_study_score < 50:
            weak_areas.append("🔴 **Study score** is low — student is missing too many classes/labs")

        if p_sleep < 5:
            weak_areas.append("🟡 **Sleep hours** are insufficient — may affect concentration")

        if p_screen > 8:
            weak_areas.append("🟡 **Screen time** is high — may distract from studies")

        if weak_areas:
            for area in weak_areas:
                st.markdown(area)
        else:
            st.success("All academic indicators are within healthy ranges ✅")
