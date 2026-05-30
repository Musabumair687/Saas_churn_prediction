import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnIQ · Prediction Engine",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# Global CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Syne:wght@600;700;800&display=swap');

/* ── Reset & Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0a0d14;
    color: #c9d1e0;
}

.stApp {
    background: #0a0d14;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 2.5rem 3rem 4rem 3rem;
    max-width: 1280px;
}

/* ── Top header bar ── */
.top-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #1e2535;
    padding-bottom: 1.5rem;
    margin-bottom: 2.5rem;
}
.logo-text {
    font-family: 'Syne', sans-serif;
    font-size: 1.5rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.5px;
}
.logo-dot {
    color: #4f8ef7;
}
.badge {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    background: #131929;
    border: 1px solid #1e2d4a;
    color: #4f8ef7;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
}

/* ── Section headers ── */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #4f8ef7;
    margin: 2.2rem 0 0.9rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, #1e2535 0%, transparent 100%);
    margin-left: 0.5rem;
}

/* ── Card panel ── */
.card {
    background: #111520;
    border: 1px solid #1a2035;
    border-radius: 12px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 0.75rem;
}

/* ── Streamlit widgets ── */
div[data-testid="stSlider"] > label,
div[data-testid="stSelectbox"] > label {
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: #7a8aaa !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.3rem !important;
}

/* Slider track */
div[data-testid="stSlider"] [role="slider"] {
    background: #4f8ef7 !important;
    border: 2px solid #1a2035 !important;
    box-shadow: 0 0 0 3px rgba(79,142,247,0.25) !important;
}
div[data-testid="stSlider"] [data-testid="stSliderTrack"] > div:first-child {
    background: #1e2535 !important;
}
div[data-testid="stSlider"] [data-testid="stSliderTrack"] > div:last-child {
    background: #4f8ef7 !important;
}
/* Slider min/max tick labels */
div[data-testid="stSlider"] div[data-testid="stTickBarMin"],
div[data-testid="stSlider"] div[data-testid="stTickBarMax"] {
    color: #8899bb !important;
    font-size: 0.75rem !important;
    font-weight: 500 !important;
}
/* Slider current-value label above thumb */
div[data-testid="stSlider"] p,
div[data-testid="stSlider"] span {
    color: #c9d1e0 !important;
    font-size: 0.8rem !important;
}

/* Selectbox */
div[data-testid="stSelectbox"] > div > div {
    background: #131929 !important;
    border: 1px solid #1e2535 !important;
    border-radius: 8px !important;
    color: #c9d1e0 !important;
    font-size: 0.88rem !important;
}

/* ── Predict button ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #2563eb, #4f8ef7);
    color: #fff;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 0.95rem;
    letter-spacing: 0.06em;
    border: none;
    border-radius: 10px;
    padding: 0.85rem 2.5rem;
    width: 100%;
    cursor: pointer;
    transition: all 0.2s ease;
    box-shadow: 0 4px 20px rgba(79,142,247,0.3);
    margin-top: 1rem;
}
div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 28px rgba(79,142,247,0.45);
    background: linear-gradient(135deg, #3b82f6, #60a5fa);
}

/* ── Result cards ── */
.result-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 1rem;
    margin: 1.5rem 0;
}
.metric-card {
    background: #111520;
    border: 1px solid #1a2035;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    text-align: center;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1;
}
.metric-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #4a5568;
    margin-top: 0.4rem;
}

/* Risk pill */
.risk-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-family: 'Syne', sans-serif;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    border-radius: 999px;
    padding: 0.5rem 1.25rem;
    margin: 0.75rem 0;
}
.risk-high   { background: rgba(239,68,68,0.12);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }
.risk-medium { background: rgba(251,191,36,0.12); color: #fbbf24; border: 1px solid rgba(251,191,36,0.3); }
.risk-low    { background: rgba(34,197,94,0.12);  color: #4ade80; border: 1px solid rgba(34,197,94,0.3); }

/* Factor list */
.factor-item {
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
    background: #131929;
    border: 1px solid #1a2535;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.85rem;
    color: #a0aec0;
}
.factor-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #4f8ef7;
    margin-top: 0.4rem;
    flex-shrink: 0;
}

/* Divider */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #1e2535 20%, #1e2535 80%, transparent);
    margin: 2rem 0;
}

/* Summary text */
.summary-text {
    font-size: 0.88rem;
    color: #7a8aaa;
    line-height: 1.65;
    padding: 1rem 1.25rem;
    background: #0e1420;
    border-left: 3px solid #4f8ef7;
    border-radius: 0 8px 8px 0;
    margin-top: 0.75rem;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0d14; }
::-webkit-scrollbar-thumb { background: #1e2535; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, feature_columns

model, feature_columns = load_artifacts()

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="top-bar">
    <div class="logo-text">Churn<span class="logo-dot">IQ</span></div>
    <span class="badge">Prediction Engine v2.0</span>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Layout: Form (left) | Results (right)
# ─────────────────────────────────────────────
left, right = st.columns([1.1, 0.9], gap="large")

with left:

    # ── Section 1: Customer Profile ──────────
    st.markdown('<div class="section-label">01 · Customer Profile</div>', unsafe_allow_html=True)
    with st.container():
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider("Age", 18, 80, 30, label_visibility="visible")
        with c2:
            gender = st.selectbox("Gender", ["Male", "Female"])
        with c3:
            region = st.selectbox("Region", ["Town", "City", "Village"])

    # ── Section 2: Account Information ───────
    st.markdown('<div class="section-label">02 · Account Information</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        tenure = st.slider("Customer Tenure (Days)", 1, 2000, 300)
    with c2:
        days_active = st.slider("Days Since Last Activity", 0, 365, 10)

    # ── Section 3: Usage Behavior ─────────────
    st.markdown('<div class="section-label">03 · Usage Behaviour</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        points = st.slider("Wallet Points", 0, 10000, 500)
    with c2:
        transaction = st.slider("Avg Transaction (PKR)", 0, 5000, 500)
    with c3:
        login_freq = st.slider("Login Freq (Days)", 0, 60, 10)

    # ── Section 4: Preferences ────────────────
    st.markdown('<div class="section-label">04 · Preferences</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        internet = st.selectbox("Internet Type", ["WiFi", "Mobile", "Fiber"])
    with c2:
        discount = st.selectbox("Special Discount Used", ["Yes", "No"])
    with c3:
        referral = st.selectbox("Joined via Referral", ["Yes", "No"])

    # ── Section 5: Feedback ───────────────────
    st.markdown('<div class="section-label">05 · Customer Feedback</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        feedback = st.selectbox("Feedback Category", [
            "Products always in Stock",
            "Reasonable Price",
            "Quality Customer Care",
            "User Friendly Website",
            "Poor Customer Service",
            "Poor Product Quality",
        ])
    with c2:
        complaint_status = st.selectbox("Complaint Status", ["Solved", "Unsolved"])

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    predict_clicked = st.button("Run Churn Analysis →")

# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────
def risk_level(prob):
    if prob >= 0.50:
        return "High Risk"
    elif prob >= 0.15:
        return "Medium Risk"
    else:
        return "Low Risk"

def get_top_factors(df):
    factors = []
    if df["points_in_wallet"].values[0] < 200:
        factors.append("Low wallet balance — customer shows low financial engagement")
    if df["avg_transaction_value"].values[0] < 300:
        factors.append("Below-average transaction value — reduced spending patterns detected")
    if df["days_since_active"].values[0] > 100:
        factors.append("Extended inactivity — customer has not engaged in over 100 days")
    if df["avg_frequency_login_days"].values[0] > 20:
        factors.append("Infrequent logins — login cadence suggests declining platform interest")
    if "Poor" in df["feedback"].values[0]:
        factors.append("Negative feedback — customer has raised quality or service concerns")
    if df["complaint_status"].values[0] == "Unsolved":
        factors.append("Open unresolved complaint — unaddressed issues elevate churn risk")
    return factors[:3]

def draw_gauge(prob):
    """Render a sleek half-donut gauge chart."""
    fig, ax = plt.subplots(figsize=(5, 2.8), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor("#111520")
    ax.set_facecolor("#111520")

    # Determine color
    if prob >= 0.5:
        color = "#f87171"
    elif prob >= 0.15:
        color = "#fbbf24"
    else:
        color = "#4ade80"

    # Background arc
    bg = mpatches.Wedge((0.5, 0.1), 0.38, 0, 180, width=0.12,
                         facecolor="#1a2035", edgecolor="none")
    ax.add_patch(bg)

    # Value arc
    angle = prob * 180
    arc = mpatches.Wedge((0.5, 0.1), 0.38, 0, angle, width=0.12,
                          facecolor=color, edgecolor="none")
    ax.add_patch(arc)

    # Center text
    ax.text(0.5, 0.18, f"{prob*100:.1f}%",
            ha="center", va="center",
            fontsize=22, fontweight="bold", color="#ffffff",
            fontfamily="DejaVu Sans")
    ax.text(0.5, 0.02, "C H U R N   P R O B A B I L I T Y",
            ha="center", va="center",
            fontsize=6.5, color="#4a5568", fontfamily="DejaVu Sans",
            fontweight="bold")

    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(-0.15, 0.6)
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig

def draw_bar(stay_pct, churn_pct):
    """Render a clean horizontal stacked bar."""
    fig, ax = plt.subplots(figsize=(5, 1.0))
    fig.patch.set_facecolor("#111520")
    ax.set_facecolor("#111520")

    ax.barh(0, stay_pct,  color="#4ade80", height=0.5, label=f"Stay  {stay_pct:.1f}%")
    ax.barh(0, churn_pct, left=stay_pct, color="#f87171", height=0.5, label=f"Churn {churn_pct:.1f}%")

    ax.set_xlim(0, 100)
    ax.axis("off")

    legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35),
                        ncol=2, frameon=False,
                        fontsize=8, labelcolor="#a0aec0")
    for patch in legend.get_patches():
        patch.set_height(8)
        patch.set_y(2)

    plt.tight_layout(pad=0.2)
    return fig

# ─────────────────────────────────────────────
# Right Panel: Results
# ─────────────────────────────────────────────
with right:
    st.markdown('<div class="section-label">Analysis Results</div>', unsafe_allow_html=True)

    if not predict_clicked:
        st.markdown("""
        <div style="
            height: 420px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            border: 1px dashed #1a2535;
            border-radius: 14px;
            color: #2a3550;
            font-family: 'Syne', sans-serif;
            font-size: 0.9rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            gap: 0.75rem;
        ">
            <div style="font-size: 2.5rem;">📡</div>
            Configure inputs and run analysis
        </div>
        """, unsafe_allow_html=True)

    else:
        # ── Build input dataframe ─────────────
        input_dict = {
            "age": age,
            "gender": gender,
            "region_category": region,
            "customer_tenure_days": tenure,
            "days_since_active": days_active,
            "points_in_wallet": points,
            "avg_transaction_value": transaction,
            "avg_frequency_login_days": login_freq,
            "internet_option": internet,
            "used_special_discount": discount,
            "joined_through_referral": referral,
            "feedback": feedback,
            "complaint_status": complaint_status,
            "medium_of_operation": "Desktop",
            "past_complaint": "No",
            "avg_session_duration": 30,
            "preferred_offer_types": "Gift Vouchers",
            "offer_application_preference": "Yes",
        }
        input_data = pd.DataFrame([input_dict]).reindex(columns=feature_columns)

        prob        = model.predict_proba(input_data)[0][1]
        level       = risk_level(prob)
        churn_pct   = prob * 100
        stay_pct    = (1 - prob) * 100

        # ── Gauge chart ───────────────────────
        st.pyplot(draw_gauge(prob), use_container_width=True)

        # ── Metric row ────────────────────────
        st.markdown(f"""
        <div class="result-grid">
            <div class="metric-card">
                <div class="metric-value" style="color:#f87171">{churn_pct:.1f}%</div>
                <div class="metric-label">Churn Risk</div>
            </div>
            <div class="metric-card">
                <div class="metric-value" style="color:#4ade80">{stay_pct:.1f}%</div>
                <div class="metric-label">Retention</div>
            </div>
            <div class="metric-card">
                <div class="metric-value" style="color:#4f8ef7">{tenure}d</div>
                <div class="metric-label">Tenure</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Risk badge ────────────────────────
        risk_class = {"High Risk": "risk-high", "Medium Risk": "risk-medium", "Low Risk": "risk-low"}[level]
        risk_icon  = {"High Risk": "⚠", "Medium Risk": "◉", "Low Risk": "✓"}[level]
        st.markdown(f'<div class="risk-pill {risk_class}">{risk_icon} &nbsp; {level}</div>', unsafe_allow_html=True)

        # ── Action message ────────────────────
        messages = {
            "High Risk":   "Immediate intervention recommended. Assign a retention specialist and issue a personalised recovery offer within 24 hours.",
            "Medium Risk": "Customer is showing early churn signals. Schedule a proactive outreach within the week and review their complaint history.",
            "Low Risk":    "Customer behaviour is stable and healthy. Continue standard engagement cadence and monitor quarterly.",
        }
        st.markdown(f'<div class="summary-text">{messages[level]}</div>', unsafe_allow_html=True)

        # ── Stacked bar ───────────────────────
        st.markdown('<div style="margin-top:1.25rem;margin-bottom:0.4rem;font-size:0.7rem;color:#4a5568;letter-spacing:0.1em;text-transform:uppercase;font-weight:600;">Probability Split</div>', unsafe_allow_html=True)
        st.pyplot(draw_bar(stay_pct, churn_pct), use_container_width=True)

        # ── Top factors ───────────────────────
        factors = get_top_factors(input_data)
        if factors:
            st.markdown('<div class="section-label" style="margin-top:1.5rem;">Key Risk Drivers</div>', unsafe_allow_html=True)
            for f in factors:
                st.markdown(f'<div class="factor-item"><div class="factor-dot"></div>{f}</div>', unsafe_allow_html=True)