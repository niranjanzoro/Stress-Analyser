"""
recommendations.py
------------------
Rule-based, personalised wellness suggestions tied to:
  1. The predicted stress/burnout level
  2. The student's actual input values vs training-data percentile thresholds
  3. The top SHAP features for that prediction

Design rules:
  - Thresholds come from training data (25th / 75th percentile), not
    arbitrary numbers. Computed in train.py and loaded from disk.
  - Suggestions are general wellness tips only -- no treatment advice.
  - If risk is 'High', ALWAYS suggest talking to a counsellor / mentor.
  - The stress model and burnout model generate independent suggestions.
  - Features that push the prediction higher are flagged as "concern areas".
"""

import sys
from pathlib import Path
from .config import STRESS_CLASSES, BURNOUT_CLASSES

# ─────────────────────────────────────────────────────────────────────────────
# Tip library (plain wellness advice, not clinical recommendations)
# ─────────────────────────────────────────────────────────────────────────────

# Keyed on feature name (must match config.py column names exactly).
# Each entry has:
#   'low_tip'  -> when the feature value is below the 25th percentile
#   'high_tip' -> when the feature value is above the 75th percentile
FEATURE_TIPS = {
    # ── Stress model features ────────────────────────────────────────────────
    "sleep_quality": {
        "low_tip":  "😴 Sleep quality is reported in the lower percentile relative to the training dataset. Consider maintaining a consistent sleep schedule and limiting screen use before bedtime.",
        "high_tip": None,
    },
    "anxiety_level": {
        "low_tip":  None,
        "high_tip": "😰 Anxiety rating is in the upper quartile relative to the training dataset. Mindful breathing exercises or campus support services can offer helpful coping strategies.",
    },
    "self_esteem": {
        "low_tip":  "💪 Self-esteem rating is in the lower quartile relative to the training dataset. Consider journaling achievements or connecting with peer support networks.",
        "high_tip": None,
    },
    "depression": {
        "low_tip":  None,
        "high_tip": "💬 Mood distress rating is in the upper quartile relative to the training dataset. Speaking with a campus counsellor, trusted mentor, or friend can provide valuable support.",
    },
    "social_support": {
        "low_tip":  "🤝 Social support rating is relatively low compared with the training cohort. Joining campus clubs, student groups, or study circles may help build connections.",
        "high_tip": None,
    },
    "study_load": {
        "low_tip":  None,
        "high_tip": "📚 Study load is in the upper quartile relative to the training dataset. Exploring time management strategies, such as breaking tasks into milestones, may ease pressure.",
    },
    "extracurricular_activities": {
        "low_tip":  "🎭 Low extracurricular participation relative to the cohort. Dedicated time for hobbies or leisure can provide a healthy balance to academic demands.",
        "high_tip": None,
    },
    "peer_pressure": {
        "low_tip":  None,
        "high_tip": "🛡️ Peer pressure is rated high relative to the training cohort. Setting personal boundaries and speaking with trusted peers or mentors can be helpful.",
    },
    "future_career_concerns": {
        "low_tip":  None,
        "high_tip": "🎯 Career concerns are in the upper quartile. Visiting campus career guidance services or talking to alumni can offer perspective and planning support.",
    },
    "academic_performance": {
        "low_tip":  "📖 Academic performance satisfaction is relatively low compared to the training cohort. Consulting instructors during office hours or academic tutoring may assist.",
        "high_tip": None,
    },
    "bullying": {
        "low_tip":  None,
        "high_tip": "🚨 Bullying concerns were indicated. Please consider reporting this to student welfare or campus counselling services. Support is available.",
    },
    "noise_level": {
        "low_tip":  None,
        "high_tip": "🔇 Ambient noise is rated high relative to training data. Exploring quiet study environments such as university libraries or ear protection may help focus.",
    },
    "living_conditions": {
        "low_tip":  "🏠 Living conditions were rated lower relative to the cohort. Consider speaking with student accommodation or residential support if issues persist.",
        "high_tip": None,
    },
    "headache": {
        "low_tip":  None,
        "high_tip": "🤕 Frequent headaches reported relative to the training cohort. Staying hydrated and taking periodic visual breaks from screens can help; consult health services if persistent.",
    },
    "breathing_problem": {
        "low_tip":  None,
        "high_tip": "🫁 Breathing discomfort reported relative to the training cohort. Gentle pacing and relaxation techniques can assist; consider consulting healthcare staff if concerned.",
    },

    # ── Burnout model features ───────────────────────────────────────────────
    "sleep_hours": {
        "low_tip":  "😴 Sleep duration is in the lower quartile relative to the survey cohort. Consistent rest routines support daily energy and cognitive focus.",
        "high_tip": None,
    },
    "study_hours": {
        "low_tip":  None,
        "high_tip": "📖 Daily study hours are in the upper quartile relative to the survey cohort. Taking scheduled breaks can maintain study effectiveness and prevent exhaustion.",
    },
    "screen_time_hrs": {
        "low_tip":  None,
        "high_tip": "📱 Recreational screen time is in the upper quartile relative to the cohort. Incorporating screen-free wind-down intervals before sleep may improve rest quality.",
    },
    "attendance_pct": {
        "low_tip":  "📅 Class attendance is lower than the majority of the cohort. If attendance challenges arise, consulting academic advisors can help address course requirements.",
        "high_tip": None,
    },
    "physical_activity_days": {
        "low_tip":  "🏃 Physical activity days are in the lower quartile relative to the survey cohort. Light daily movement or short walks can support physical wellbeing.",
        "high_tip": None,
    },
    "caffeine_per_day": {
        "low_tip":  None,
        "high_tip": "☕ Caffeine consumption is in the upper quartile relative to the survey cohort. Moderating intake, especially later in the day, may benefit rest and calm.",
    },
    "academic_workload": {
        "low_tip":  None,
        "high_tip": "📚 Academic workload is rated high relative to the cohort. Speaking with advisors or tutors can help explore workload balancing options.",
    },
    "exam_pressure": {
        "low_tip":  None,
        "high_tip": "📝 Exam pressure is rated high relative to the cohort. Structured revision schedules and study groups can help distribute preparation evenly.",
    },
}

# ── General tips regardless of specific features ─────────────────────────────
GENERAL_TIPS = {
    "Low":      ["✅ Your {domain} level is low. Keep up your healthy habits!",
                 "🌟 Great self-care. Continue prioritising sleep, exercise and social connections."],
    "Medium":   ["[!]️ Moderate {domain} detected. Small changes now can prevent escalation.",
                 "🧘 Consider adding a 10-minute mindfulness or relaxation routine to your day."],
    "Moderate": ["[!]️ Moderate {domain} risk detected. Small changes now can prevent escalation.",
                 "🧘 Consider adding a 10-minute mindfulness or relaxation routine to your day."],
    "High":     ["🔴 High {domain} detected. Please prioritise your wellbeing.",
                 "💬 **We strongly encourage you to speak with a college counsellor, "
                 "mental health professional, or a trusted mentor or friend.**",
                 "📞 Contact your college's student support / counselling centre for help."],
}

DISCLAIMER = (
    "\n---\n"
    "[!]️ **Disclaimer:** These are general wellness suggestions, NOT medical "
    "or psychological advice. This tool is an early-awareness screening aid "
    "only. Always consult a qualified professional for personal health concerns."
)


# ─────────────────────────────────────────────────────────────────────────────
# Core recommendation logic
# ─────────────────────────────────────────────────────────────────────────────

def _feature_tips(feature: str, value: float, thresholds: dict) -> list[str]:
    """Return tips for one feature based on its value vs training percentiles."""
    tips = []
    if feature not in FEATURE_TIPS or feature not in thresholds:
        return tips
    tip_dict = FEATURE_TIPS[feature]
    p25 = thresholds[feature]["p25"]
    p75 = thresholds[feature]["p75"]

    if value <= p25 and tip_dict.get("low_tip"):
        tips.append(tip_dict["low_tip"])
    elif value >= p75 and tip_dict.get("high_tip"):
        tips.append(tip_dict["high_tip"])
    return tips


def get_stress_recommendations(
    prediction: str,
    input_data: dict,
    thresholds: dict,
    top_shap_features: list[tuple] | None = None,
) -> list[str]:
    """
    Generate personalised stress recommendations.

    Parameters
    ----------
    prediction        : 'Low', 'Medium', or 'High'
    input_data        : dict of {feature: value} from the student's inputs
    thresholds        : dict from load_thresholds('stress')
    top_shap_features : list of (feature_name, shap_value), sorted by |value|

    Returns
    -------
    list of recommendation strings
    """
    domain = "stress"
    tips = []

    # General tips for this level
    for t in GENERAL_TIPS.get(prediction, []):
        tips.append(t.format(domain=domain))

    # Feature-specific tips from SHAP (top drivers only)
    if top_shap_features:
        concern_features = [f for f, sv in top_shap_features if sv > 0]
    else:
        concern_features = list(input_data.keys())

    for feat in concern_features[:5]:
        val = input_data.get(feat)
        if val is not None:
            tips.extend(_feature_tips(feat, float(val), thresholds))

    tips.append(DISCLAIMER)
    return _deduplicate(tips)


def get_burnout_recommendations(
    prediction: str,
    input_data: dict,
    thresholds: dict,
    top_shap_features: list[tuple] | None = None,
) -> list[str]:
    """
    Generate personalised burnout recommendations.

    Parameters
    ----------
    prediction        : 'Low', 'Moderate', or 'High'
    input_data        : dict of {feature: value}
    thresholds        : dict from load_thresholds('burnout')
    top_shap_features : list of (feature_name, shap_value)

    Returns
    -------
    list of recommendation strings
    """
    domain = "burnout"
    tips = []

    for t in GENERAL_TIPS.get(prediction, []):
        tips.append(t.format(domain=domain))

    if top_shap_features:
        concern_features = [f for f, sv in top_shap_features if sv > 0]
    else:
        concern_features = list(input_data.keys())

    for feat in concern_features[:5]:
        val = input_data.get(feat)
        if val is not None:
            tips.extend(_feature_tips(feat, float(val), thresholds))

    tips.append(DISCLAIMER)
    return _deduplicate(tips)


def _deduplicate(tips: list[str]) -> list[str]:
    """Remove duplicate tips while preserving order."""
    seen = set()
    out  = []
    for t in tips:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out
