"""
streamlit_app.py
----------------
Student Stress and Burnout Predictor: An Explainable ML System for Early Awareness.

This early-awareness screening tool predicts:
  1. Stress Level (Low / Medium / High) from the Kaggle Student Stress Factors cohort.
  2. Burnout Risk (Low / Moderate / High) from an exploratory student survey.
Explanations are provided via SHAP feature attributions and actionable, non-causal wellness suggestions.
"""

import json
import streamlit as st

from src.config import (
    ROOT,
    STRESS_FEATURES, STRESS_FEATURE_RANGES, STRESS_FEATURE_LABELS,
    STRESS_CLASSES,
    BURNOUT_NUMERIC_FEATURES, BURNOUT_CATEGORICAL_FEATURES,
    BURNOUT_FEATURE_RANGES, BURNOUT_FEATURE_LABELS,
    BURNOUT_CLASSES, FIELD_OF_STUDY_OPTIONS, GENDER_OPTIONS,
)
from src.predictor import InputValidationError, ModelNotReadyError, PredictorService

# ── Dataset Median / Mode Defaults (Derived from genuine training data) ───────
STRESS_DEFAULTS = {
    "anxiety_level": 11,
    "self_esteem": 19,
    "mental_health_history": 0,
    "depression": 12,
    "headache": 3,
    "blood_pressure": 2,
    "sleep_quality": 3,
    "breathing_problem": 3,
    "noise_level": 3,
    "living_conditions": 2,
    "safety": 2,
    "basic_needs": 3,
    "academic_performance": 2,
    "study_load": 2,
    "teacher_student_relationship": 2,
    "future_career_concerns": 2,
    "social_support": 2,
    "peer_pressure": 2,
    "extracurricular_activities": 3,
    "bullying": 3,
}

BURNOUT_DEFAULTS = {
    "age": 21.0,
    "sleep_hours": 7.3,
    "study_hours": 8.0,
    "screen_time_hrs": 7.5,
    "attendance_pct": 75.0,
    "physical_activity_days": 4.0,
    "caffeine_per_day": 2.0,
    "academic_workload": 3,
    "exam_pressure": 3,
    "social_support": 3,
    "year_of_study": 3,
    "field_of_study": "Engineering / Technology",
    "gender": "Female",
}

# ── Streamlit Page Configuration ──────────────────────────────────────────────
st.set_page_config(
    page_title="Student Stress & Burnout Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom Minimalist Styling ─────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1e293b;
        margin-bottom: 2px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #64748b;
        margin-bottom: 1.2rem;
    }
    .disclaimer-box {
        background-color: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 14px 18px;
        border-radius: 6px;
        margin-bottom: 20px;
        font-size: 0.92rem;
        color: #334155;
    }
    .card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .badge-low {
        background-color: #dcfce7;
        color: #15803d;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .badge-med {
        background-color: #fef3c7;
        color: #b45309;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .badge-high {
        background-color: #fee2e2;
        color: #b91c1c;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .resource-card {
        background-color: #f1f5f9;
        border-radius: 8px;
        padding: 14px;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained models...")
def get_predictor() -> PredictorService:
    """Load shared prediction service once per Streamlit session."""
    return PredictorService()


def get_badge_html(label: str) -> str:
    lbl_lower = label.lower()
    if "low" in lbl_lower:
        cls = "badge-low"
    elif "med" in lbl_lower or "mod" in lbl_lower:
        cls = "badge-med"
    else:
        cls = "badge-high"
    return f"<span class='{cls}'>{label.upper()}</span>"


def main():
    predictor = get_predictor()
    meta_bundle = predictor.get_metadata()
    s_meta = meta_bundle.get("stress_model", {})
    b_meta = meta_bundle.get("burnout_model", {})

    # ── Top Header ────────────────────────────────────────────────────────────
    st.markdown("<div class='main-header'>Student Stress and Burnout Predictor</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>An Explainable ML Early-Awareness Screening Tool</div>", unsafe_allow_html=True)

    # ── Mandatory Clinical Disclaimer ─────────────────────────────────────────
    st.markdown("""
    <div class='disclaimer-box'>
        <strong>Disclaimer:</strong> This tool is an early-awareness screening and educational decision aid. 
        It is <strong>NOT</strong> a medical, psychiatric, or psychological diagnosis. 
        If you or someone you know is experiencing persistent distress or mental health challenges, please reach out to professional campus counselling services.
    </div>
    """, unsafe_allow_html=True)

    # ── Navigation Tabs ───────────────────────────────────────────────────────
    tab_stress, tab_burnout, tab_methodology = st.tabs([
        "📊 Stress Level Screening",
        "🎯 Burnout Risk Screening (Exploratory)",
        "📖 Methodology & Data Dictionary"
    ])

    # =========================================================================
    # TAB 1: STRESS SCREENING
    # =========================================================================
    with tab_stress:
        st.subheader("Student Profile & Lifestyle Inputs (Stress Assessment)")
        st.caption("Features are derived from the Kaggle Student Stress Factors cohort (N=1,100). Defaults reflect cohort median values.")

        with st.form("stress_form"):
            col_left, col_right = st.columns(2, gap="large")

            stress_inputs = {}

            with col_left:
                st.markdown("##### 🧠 Academic & Psychological Factors")
                stress_inputs["anxiety_level"] = st.slider(
                    "Anxiety Rating (0-21)", 0, 21, STRESS_DEFAULTS["anxiety_level"],
                    help="Self-rated anxiety indicator"
                )
                stress_inputs["depression"] = st.slider(
                    "Depression Score (0-27)", 0, 27, STRESS_DEFAULTS["depression"],
                    help="Self-rated mood distress score"
                )
                stress_inputs["self_esteem"] = st.slider(
                    "Self-Esteem Index (0-30)", 0, 30, STRESS_DEFAULTS["self_esteem"],
                    help="Self-esteem appraisal scale"
                )
                stress_inputs["mental_health_history"] = st.selectbox(
                    "Prior Mental Health History", [0, 1],
                    index=STRESS_DEFAULTS["mental_health_history"],
                    format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
                )
                stress_inputs["academic_performance"] = st.slider(
                    "Academic Performance Satisfaction (0-5)", 0, 5, STRESS_DEFAULTS["academic_performance"]
                )
                stress_inputs["study_load"] = st.slider(
                    "Study Load & Coursework (0-5)", 0, 5, STRESS_DEFAULTS["study_load"]
                )
                stress_inputs["teacher_student_relationship"] = st.slider(
                    "Teacher-Student Relationship Quality (0-5)", 0, 5, STRESS_DEFAULTS["teacher_student_relationship"]
                )
                stress_inputs["future_career_concerns"] = st.slider(
                    "Future Career Concerns (0-5)", 0, 5, STRESS_DEFAULTS["future_career_concerns"]
                )
                stress_inputs["peer_pressure"] = st.slider(
                    "Peer Pressure (0-5)", 0, 5, STRESS_DEFAULTS["peer_pressure"]
                )
                stress_inputs["bullying"] = st.slider(
                    "Harassment / Bullying Experience (0-5)", 0, 5, STRESS_DEFAULTS["bullying"]
                )

            with col_right:
                st.markdown("##### 🌿 Lifestyle, Somatic & Environment")
                stress_inputs["sleep_quality"] = st.slider(
                    "Sleep Quality (0-5)", 0, 5, STRESS_DEFAULTS["sleep_quality"],
                    help="0 = Extremely poor, 5 = Excellent"
                )
                stress_inputs["headache"] = st.slider(
                    "Headache Frequency (0-5)", 0, 5, STRESS_DEFAULTS["headache"]
                )
                stress_inputs["blood_pressure"] = st.slider(
                    "Blood Pressure Rating (1-3)", 1, 3, STRESS_DEFAULTS["blood_pressure"],
                    help="1 = Normal, 2 = Elevated, 3 = High"
                )
                stress_inputs["breathing_problem"] = st.slider(
                    "Breathing Difficulty Frequency (0-5)", 0, 5, STRESS_DEFAULTS["breathing_problem"]
                )
                stress_inputs["noise_level"] = st.slider(
                    "Ambient Environmental Noise (0-5)", 0, 5, STRESS_DEFAULTS["noise_level"]
                )
                stress_inputs["living_conditions"] = st.slider(
                    "Living Conditions Satisfaction (0-5)", 0, 5, STRESS_DEFAULTS["living_conditions"]
                )
                stress_inputs["safety"] = st.slider(
                    "Personal Safety (0-5)", 0, 5, STRESS_DEFAULTS["safety"]
                )
                stress_inputs["basic_needs"] = st.slider(
                    "Basic Needs Met (0-5)", 0, 5, STRESS_DEFAULTS["basic_needs"]
                )
                stress_inputs["social_support"] = st.slider(
                    "Social Support Level (0-3)", 0, 3, STRESS_DEFAULTS["social_support"]
                )
                stress_inputs["extracurricular_activities"] = st.slider(
                    "Extracurricular Engagement (0-5)", 0, 5, STRESS_DEFAULTS["extracurricular_activities"]
                )

            submit_stress = st.form_submit_button("Run Prediction & Analysis", use_container_width=True)

        if submit_stress:
            try:
                res = predictor.predict_stress(stress_inputs)
            except InputValidationError as exc:
                st.error("Input validation failed: " + "; ".join(exc.errors))
            except ModelNotReadyError:
                st.error("Stress model pipeline is not loaded. Please train the model via `python main.py train`.")
            else:
                pred_label = res["predicted_label"]
                prob_map = res["class_probabilities"]
                top_shap = res["top_factors"]
                recs = res["recommendations"]

                st.markdown("---")
                st.markdown("### Prediction Results")

                col_res, col_shap = st.columns([1, 1], gap="large")

                with col_res:
                    st.markdown("#### Stress Assessment Card")
                    st.markdown(f"**Predicted Level:** {get_badge_html(pred_label)}", unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("**Predicted Class Probability:**")
                    for cls in STRESS_CLASSES:
                        p_val = prob_map.get(cls, 0.0)
                        st.write(f"• **{cls}:** {p_val * 100:.1f}%")
                        st.progress(p_val)

                    st.caption("Probabilities indicate the model's posterior confidence distribution across classes.")

                with col_shap:
                    st.markdown("#### Why This Prediction? (SHAP Feature Contributions)")
                    st.markdown(f"Top contributing factors toward predicting **{pred_label}**:")
                    if res.get("shap_available") and top_shap:
                        for tf in top_shap:
                            feat = tf["feature"]
                            val = tf["impact"]
                            feat_name = feat.replace('_', ' ').title()
                            val_inp = stress_inputs.get(feat, "-")
                            st.write(f"- **{feat_name}** (`{val_inp}`): contributed **{val:+.3f}** toward predicting {pred_label}")
                    else:
                        st.info("Local SHAP attributions are unavailable in this runtime; prediction and recommendations remain active.")

                    st.info("ℹ️ **Note:** SHAP explains model decisions. These factors represent statistical associations learned from the dataset, not proven medical causes.")

                # Wellness & Support Suggestions
                st.markdown("---")
                st.markdown("### Wellness & Support Suggestions")
                st.caption("Suggestions are contextualized against training cohort percentiles (25th and 75th quartiles).")

                for r in recs:
                    if "Disclaimer" not in r:
                        st.markdown(f"• {r}")

                st.markdown("""
                <div class='resource-card'>
                    <strong>Campus & Community Resources:</strong><br>
                    • <strong>Campus Student Counselling Services:</strong> Student Wellness Center (Mon-Fri, 9am - 5pm)<br>
                    • <strong>24/7 Crisis Support:</strong> National Mental Health Helpline (Free & Confidential)
                </div>
                """, unsafe_allow_html=True)

    # =========================================================================
    # TAB 2: BURNOUT SCREENING (EXPLORATORY)
    # =========================================================================
    with tab_burnout:
        st.subheader("Student Profile & Lifestyle Inputs (Burnout Risk Screening)")
        st.warning("⚠️ **Exploratory Pilot Notice:** The burnout model was trained on a small exploratory survey pilot (N=90) without questionnaire leakage. Metrics reflect pilot variance and must not be interpreted as a validated clinical tool.")

        with st.form("burnout_form"):
            b_left, b_right = st.columns(2, gap="large")

            burnout_inputs = {}

            with b_left:
                st.markdown("##### 📚 Academic & Demographic Profile")
                burnout_inputs["age"] = st.number_input("Age (Years)", 17.0, 35.0, BURNOUT_DEFAULTS["age"], step=1.0)
                burnout_inputs["field_of_study"] = st.selectbox("Field of Study", FIELD_OF_STUDY_OPTIONS, index=0)
                burnout_inputs["gender"] = st.selectbox("Gender Identity", GENDER_OPTIONS, index=1)
                burnout_inputs["year_of_study"] = st.slider("Year of Study (1-5)", 1, 5, int(BURNOUT_DEFAULTS["year_of_study"]))
                burnout_inputs["academic_workload"] = st.slider(
                    "Academic Workload (1=Very Low, 5=Very High)", 1, 5, int(BURNOUT_DEFAULTS["academic_workload"])
                )
                burnout_inputs["exam_pressure"] = st.slider(
                    "Exam Pressure (1=Very Low, 5=Very High)", 1, 5, int(BURNOUT_DEFAULTS["exam_pressure"])
                )
                burnout_inputs["attendance_pct"] = st.slider(
                    "Class Attendance Percentage (%)", 0.0, 100.0, BURNOUT_DEFAULTS["attendance_pct"], step=1.0
                )

            with b_right:
                st.markdown("##### 🛌 Daily Habits & Physical Wellbeing")
                burnout_inputs["sleep_hours"] = st.slider(
                    "Nightly Sleep Hours", 0.0, 16.0, BURNOUT_DEFAULTS["sleep_hours"], step=0.5
                )
                burnout_inputs["study_hours"] = st.slider(
                    "Daily Study Hours", 0.0, 18.0, BURNOUT_DEFAULTS["study_hours"], step=0.5
                )
                burnout_inputs["screen_time_hrs"] = st.slider(
                    "Recreational Screen Time (hrs/day)", 0.0, 18.0, BURNOUT_DEFAULTS["screen_time_hrs"], step=0.5
                )
                burnout_inputs["physical_activity_days"] = st.slider(
                    "Physical Activity (Days/Week)", 0.0, 7.0, BURNOUT_DEFAULTS["physical_activity_days"], step=1.0
                )
                burnout_inputs["caffeine_per_day"] = st.slider(
                    "Caffeinated Drinks per Day", 0.0, 15.0, BURNOUT_DEFAULTS["caffeine_per_day"], step=1.0
                )
                burnout_inputs["social_support"] = st.slider(
                    "Social Support (1=Very Poor, 5=Very Good)", 1, 5, int(BURNOUT_DEFAULTS["social_support"])
                )

            submit_burnout = st.form_submit_button("Run Prediction & Analysis", use_container_width=True)

        if submit_burnout:
            try:
                b_res = predictor.predict_burnout(burnout_inputs)
            except InputValidationError as exc:
                st.error("Input validation failed: " + "; ".join(exc.errors))
            except ModelNotReadyError:
                st.error("Burnout model pipeline is not loaded. Train the model via `python main.py train`.")
            else:
                b_pred_label = b_res["predicted_label"]
                b_prob_map = b_res["class_probabilities"]
                b_top_shap = b_res["top_factors"]
                b_recs = b_res["recommendations"]

                st.markdown("---")
                st.markdown("### Prediction Results")

                b_col_res, b_col_shap = st.columns([1, 1], gap="large")

                with b_col_res:
                    st.markdown("#### Burnout Risk Card")
                    st.markdown(f"**Predicted Risk:** {get_badge_html(b_pred_label)}", unsafe_allow_html=True)
                    st.caption("Pilot status: Exploratory model based on Copenhagen Burnout Inventory scoring.")
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("**Predicted Class Probability:**")
                    for cls in BURNOUT_CLASSES:
                        p_val = b_prob_map.get(cls, 0.0)
                        st.write(f"• **{cls}:** {p_val * 100:.1f}%")
                        st.progress(p_val)

                with b_col_shap:
                    st.markdown("#### Why This Prediction? (Key Factors)")
                    st.markdown(f"Key contributing lifestyle factors toward predicting **{b_pred_label}**:")
                    if b_res.get("shap_available") and b_top_shap:
                        for tf in b_top_shap:
                            feat = tf["feature"]
                            val = tf["impact"]
                            feat_name = feat.replace('_', ' ').title()
                            val_inp = burnout_inputs.get(feat, "-")
                            st.write(f"- **{feat_name}** (`{val_inp}`): contributed **{val:+.3f}** toward predicting {b_pred_label}")
                    else:
                        st.info("Local SHAP attributions are unavailable in this runtime; prediction and recommendations remain active.")

                    st.info("ℹ️ **Note:** These factors reflect observed survey patterns in the pilot cohort, not proven causes.")

                # Wellness & Support Suggestions
                st.markdown("---")
                st.markdown("### Wellness & Support Suggestions")
                st.caption("Suggestions are non-clinical lifestyle considerations comparing your inputs against cohort distributions.")

                for r in b_recs:
                    if "Disclaimer" not in r:
                        st.markdown(f"• {r}")

                st.markdown("""
                <div class='resource-card'>
                    <strong>Campus & Community Resources:</strong><br>
                    • <strong>Academic Advisory & Mentorship:</strong> Department Student Welfare Office<br>
                    • <strong>Campus Counselling Center:</strong> Confidential peer and professional support available.
                </div>
                """, unsafe_allow_html=True)

    # =========================================================================
    # TAB 3: METHODOLOGY & DATA DICTIONARY
    # =========================================================================
    with tab_methodology:
        st.subheader("Methodology, Targets, and Data Governance")

        stress_dist_text = "3 categories (Low, Medium, High)"
        dataset_card_path = ROOT / "data" / "DATASET_CARD.json"
        if dataset_card_path.exists():
            try:
                _card = json.loads(dataset_card_path.read_text(encoding="utf-8"))
                _stress_target = _card.get("datasets", {}).get("stress", {}).get("target", {})
                _dist = _stress_target.get("class_distribution", {})
                _total = sum(int(v) for v in _dist.values()) if _dist else 0
                if _dist and _total > 0:
                    _parts = [f"{k} ({(int(v) / _total) * 100:.1f}\\%)" for k, v in _dist.items()]
                    stress_dist_text = "3 balanced categories: " + ", ".join(_parts)
            except (OSError, ValueError, TypeError):
                pass

        st.markdown(f"""
        #### 1. Machine Learning Strategy & Anti-Leakage Rules
        - **Stress Model:**
          - **Dataset:** Genuine Kaggle Student Stress Factors dataset ($N=1,100$, 20 features).
          - **Target:** `stress_level` mapped to {stress_dist_text}.
          - **Anti-Leakage:** `stress_level` is dropped before feature extraction. All preprocessing (scaling and median imputation) is encapsulated inside scikit-learn Pipelines.
        - **Burnout Model:**
          - **Dataset:** Student survey pilot ($N=90$, 13 features).
          - **Target Construction:** Copenhagen Burnout Inventory (CBI) 12-item composite scale ($0-100$).
          - **Anti-Leakage Rule:** All 12 CBI items ($Q15-Q26$) and single-item `self_rated_stress` are strictly removed prior to modeling. Only external demographic and lifestyle indicators are passed to the model.
          - **Exploratory Status:** Due to $N=90$, Repeated Stratified Cross-Validation ($5 \\times 5$) is reported to prevent over-optimistic lucky split claims.
        """)

        st.markdown("#### 2. Models & Test Performance Summary")
        if s_meta:
            st.write(f"• **Stress Model Selected:** `{s_meta.get('model_name')}` (CV Macro F1 = {s_meta.get('metrics', {}).get('cv_f1_mean', 0.0):.4f})")
        if b_meta:
            st.write(f"• **Burnout Model Selected:** `{b_meta.get('model_name')}` (CV Macro F1 = {b_meta.get('metrics', {}).get('cv_f1_mean', 0.0):.4f}, *Exploratory Pilot*)")


if __name__ == "__main__":
    main()
