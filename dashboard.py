import time
import random
from datetime import datetime

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="FailSafe AI",
    page_icon="🛰️",
    layout="wide",
)

API_URL = "http://127.0.0.1:8000/analyze"
EARTH_IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/9/97/The_Earth_seen_from_Apollo_17.jpg/600px-The_Earth_seen_from_Apollo_17.jpg"

if "page" not in st.session_state:
    st.session_state.page = "home"

if "nav" not in st.session_state:
    st.session_state.nav = "Home"

if "analysis_data" not in st.session_state:
    st.session_state.analysis_data = None

if "live_case" not in st.session_state:
    st.session_state.live_case = None

if "previous_case" not in st.session_state:
    st.session_state.previous_case = None

if "history" not in st.session_state:
    st.session_state.history = []

if "logs" not in st.session_state:
    st.session_state.logs = []

if "sim_case" not in st.session_state:
    st.session_state.sim_case = None


def inject_css():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 15% 10%, rgba(34,211,238,0.08), transparent 22%),
                radial-gradient(circle at 85% 10%, rgba(168,85,247,0.14), transparent 24%),
                radial-gradient(circle at 50% 0%, rgba(59,130,246,0.08), transparent 30%),
                linear-gradient(180deg, #030712 0%, #061120 45%, #040b17 100%);
            color: #f8fafc;
        }

        .block-container {
            max-width: 1480px;
            padding-top: 2.2rem;
            padding-bottom: 2rem;
        }

        .section-card {
            background: rgba(9, 16, 31, 0.78);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 24px;
            padding: 1rem 1rem 0.95rem 1rem;
            box-shadow: 0 12px 32px rgba(0,0,0,0.22);
            margin-bottom: 1rem;
        }

        .section-kicker {
            color: #67e8f9;
            font-size: 0.8rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            margin-bottom: 0.35rem;
        }

        .status-pill {
            display: inline-block;
            padding: 0.45rem 0.85rem;
            border-radius: 999px;
            font-size: 0.92rem;
            font-weight: 800;
            margin-bottom: 0.7rem;
        }

        .critical {
            background: rgba(239,68,68,0.18);
            color: #fda4af;
            border: 1px solid rgba(239,68,68,0.42);
            box-shadow: 0 0 18px rgba(239,68,68,0.18);
        }

        .high {
            background: rgba(249,115,22,0.18);
            color: #fdba74;
            border: 1px solid rgba(249,115,22,0.34);
        }

        .moderate {
            background: rgba(234,179,8,0.18);
            color: #fde68a;
            border: 1px solid rgba(234,179,8,0.34);
        }

        .low {
            background: rgba(34,197,94,0.18);
            color: #86efac;
            border: 1px solid rgba(34,197,94,0.34);
        }

        .alert-banner {
            border-radius: 20px;
            padding: 1rem 1.1rem;
            margin-bottom: 1rem;
            font-weight: 700;
            border: 1px solid rgba(239,68,68,0.35);
            background: linear-gradient(90deg, rgba(127,29,29,0.45), rgba(69,10,10,0.28));
            color: #fecaca;
            box-shadow: 0 0 20px rgba(239,68,68,0.08);
        }

        .summary-box {
            background: linear-gradient(135deg, rgba(15,23,42,0.82), rgba(9,15,28,0.82));
            border: 1px solid rgba(34,211,238,0.14);
            border-radius: 18px;
            padding: 1rem;
            color: #e2e8f0;
            line-height: 1.65;
        }

        .system-log {
            background: rgba(2,6,23,0.88);
            border: 1px solid rgba(255,255,255,0.06);
            border-radius: 16px;
            padding: 0.8rem 0.9rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.88rem;
            color: #cbd5e1;
            line-height: 1.65;
            max-height: 280px;
            overflow-y: auto;
        }

        .log-ok { color: #86efac; }
        .log-warn { color: #fde68a; }
        .log-danger { color: #fca5a5; }
        .log-info { color: #93c5fd; }

        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(10,18,35,0.95), rgba(7,13,26,0.95));
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 18px;
            padding: 0.85rem 0.9rem 0.7rem 0.9rem;
            box-shadow: 0 10px 28px rgba(0,0,0,0.18);
        }

        div[data-testid="stMetricLabel"] {
            color: #93c5fd !important;
            font-weight: 700;
        }

        div[data-testid="stMetricValue"] {
            color: #f8fafc !important;
        }

        .stButton > button {
            width: 100%;
            border-radius: 16px;
            border: 1px solid rgba(34,211,238,0.28);
            background: linear-gradient(90deg, #06b6d4, #3b82f6 55%, #8b5cf6);
            color: white;
            font-weight: 800;
            padding: 0.82rem 1rem;
            box-shadow: 0 10px 28px rgba(59,130,246,0.22);
        }

        .action-card {
            background: rgba(10,18,35,0.72);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 20px;
            padding: 1rem;
            min-height: 205px;
        }

        .action-card.best {
            border: 1px solid rgba(34,197,94,0.42);
            box-shadow: 0 0 20px rgba(34,197,94,0.10);
        }

        .action-rank {
            color: #67e8f9;
            font-size: 0.8rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            margin-bottom: 0.45rem;
        }

        .action-title {
            color: #f8fafc;
            font-size: 1.1rem;
            font-weight: 900;
            margin-bottom: 0.8rem;
        }

        .action-row {
            color: #cbd5e1;
            font-size: 0.95rem;
            margin-bottom: 0.3rem;
        }

        .good { color: #86efac; font-weight: 800; }
        .warn { color: #fdba74; font-weight: 800; }
        .bad { color: #fda4af; font-weight: 800; }

        .center-action {
            margin-top: 0.7rem;
            background: rgba(10,18,35,0.72);
            border: 1px solid rgba(34,197,94,0.24);
            border-radius: 20px;
            padding: 0.95rem 1rem;
            text-align: center;
            box-shadow: 0 0 18px rgba(34,197,94,0.08);
        }

        .center-action-kicker {
            color: #86efac;
            font-size: 0.92rem;
            font-weight: 800;
            margin-bottom: 0.3rem;
        }

        .center-action-title {
            color: #f8fafc;
            font-size: 1.7rem;
            font-weight: 900;
            letter-spacing: -0.03em;
        }

        .subsystem-card {
            background: rgba(2,6,23,0.62);
            border: 1px solid rgba(255,255,255,0.06);
            border-radius: 16px;
            padding: 0.8rem 0.9rem;
        }

        .subsystem-title {
            color: #cbd5e1;
            font-size: 0.92rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }

        .sim-box {
            background: rgba(6, 14, 27, 0.78);
            border: 1px solid rgba(103,232,249,0.12);
            border-radius: 18px;
            padding: 0.95rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def risk_label(risk_score: float):
    if risk_score >= 80:
        return "CRITICAL", "critical"
    if risk_score >= 50:
        return "HIGH", "high"
    if risk_score >= 25:
        return "MODERATE", "moderate"
    return "LOW", "low"


def build_summary(case: dict, explanation: dict, recommendations: list[dict]) -> str:
    inc = explanation.get("top_risk_increasing_factors", [])
    top_features = [item["feature"] for item in inc[:2]]
    feature_text = " and ".join(top_features) if top_features else "multiple telemetry features"
    best_action = recommendations[0]["action"] if recommendations else "monitor the system"

    return (
        f"Unit {case['unit_number']} entered a mission-critical state. "
        f"Risk score is {case['risk_score']:.2f}% with LSTM failure probability {case['lstm_failure_probability']:.3f}. "
        f"Primary instability is concentrated in {feature_text}. "
        f"Remaining useful life is {case['RUL']} cycles. "
        f"Operator guidance: {best_action}."
    )


def score_class(val: float) -> str:
    if val >= 2:
        return "good"
    if val >= 0.5:
        return "warn"
    return "bad"


def render_top_nav():
    nav_left, nav_mid, nav_right = st.columns([1.2, 2.2, 1.1], gap="small")

    with nav_left:
        st.markdown("### 🟣 FAILSAFE AI")

    with nav_mid:
        c1, c2, c3, c4 = st.columns(4)
        if c1.button("Home", key="nav_home"):
            st.session_state.nav = "Home"
            st.session_state.page = "home"
            st.rerun()
        if c2.button("Telemetry", key="nav_telemetry"):
            st.session_state.nav = "Telemetry"
        if c3.button("Insights", key="nav_insights"):
            st.session_state.nav = "Insights"
        if c4.button("Actions", key="nav_actions"):
            st.session_state.nav = "Actions"

    with nav_right:
        i1, i2, i3 = st.columns(3)
        i1.button("⌕", key="search_btn")
        i2.button("⚙", key="settings_btn")
        i3.button("◎", key="target_btn")

    st.markdown("---")


def globe_html(risk_score: float = 0.0):
    glow = "rgba(239,68,68,0.25)" if risk_score >= 80 else "rgba(139,92,246,0.20)"
    return f"""
    <html>
    <head>
    <style>
    body {{
        margin: 0;
        background: transparent;
        font-family: Inter, system-ui, sans-serif;
        overflow: hidden;
    }}

    .wrap {{
        width: 100%;
        height: 430px;
        position: relative;
        display: flex;
        align-items: center;
        justify-content: center;
    }}

    .title {{
        position: absolute;
        top: 0;
        width: 100%;
        text-align: center;
        color: #f8fafc;
        font-size: 4rem;
        font-weight: 900;
        letter-spacing: -0.05em;
    }}

    .orbit-outer, .orbit-inner {{
        position: absolute;
        border-radius: 50%;
        left: 50%;
        top: 57%;
        transform: translate(-50%, -50%);
    }}

    .orbit-outer {{
        width: 500px;
        height: 180px;
        border: 3px solid rgba(34,211,238,0.38);
        box-shadow: 0 0 22px rgba(34,211,238,0.10);
    }}

    .orbit-inner {{
        width: 350px;
        height: 120px;
        border: 2px solid rgba(168,85,247,0.32);
    }}

    .planet-wrap {{
        position: absolute;
        top: 57%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 220px;
        height: 220px;
        border-radius: 50%;
        overflow: hidden;
        box-shadow:
            0 0 24px rgba(59,130,246,0.26),
            0 0 70px {glow};
        border: 8px solid rgba(3,7,18,0.9);
    }}

    .planet-wrap img {{
        width: 100%;
        height: 100%;
        object-fit: cover;
    }}

    .satellite {{
        position: absolute;
        width: 54px;
        height: 20px;
        display: flex;
        align-items: center;
        justify-content: center;
    }}

    .satellite .body {{
        width: 28px;
        height: 16px;
        border-radius: 3px;
        background: #cbd5e1;
    }}

    .satellite .panel {{
        width: 16px;
        height: 12px;
        border-radius: 2px;
        margin: 0 2px;
    }}

    .satellite.cyan .panel {{ background: #67e8f9; box-shadow: 0 0 10px rgba(103,232,249,0.5); }}
    .satellite.purple .panel {{ background: #a855f7; box-shadow: 0 0 10px rgba(168,85,247,0.5); }}
    .satellite.blue .panel {{ background: #60a5fa; box-shadow: 0 0 10px rgba(96,165,250,0.5); }}

    .sat-top {{ top: 82px; left: 50%; transform: translateX(-50%); }}
    .sat-left {{ top: 188px; left: 42px; }}
    .sat-right {{ top: 188px; right: 42px; }}

    .dot {{
        position: absolute;
        width: 8px;
        height: 8px;
        border-radius: 50%;
    }}
    .dot.cyan {{ background: #67e8f9; box-shadow: 0 0 10px rgba(103,232,249,0.65); }}
    .dot.purple {{ background: #c084fc; box-shadow: 0 0 10px rgba(192,132,252,0.65); }}

    .d1 {{ top: 126px; left: 90px; }}
    .d2 {{ top: 114px; right: 90px; }}
    .d3 {{ bottom: 98px; left: 140px; }}
    .d4 {{ bottom: 108px; right: 140px; }}
    </style>
    </head>
    <body>
        <div class="wrap">
            <div class="title">FAILSAFE AI</div>

            <div class="orbit-outer"></div>
            <div class="orbit-inner"></div>

            <div class="dot cyan d1"></div>
            <div class="dot purple d2"></div>
            <div class="dot purple d3"></div>
            <div class="dot cyan d4"></div>

            <div class="satellite blue sat-top">
                <div class="panel"></div><div class="body"></div><div class="panel"></div>
            </div>

            <div class="satellite cyan sat-left">
                <div class="panel"></div><div class="body"></div><div class="panel"></div>
            </div>

            <div class="satellite purple sat-right">
                <div class="panel"></div><div class="body"></div><div class="panel"></div>
            </div>

            <div class="planet-wrap">
                <img src="{EARTH_IMAGE_URL}" alt="Earth"/>
            </div>
        </div>
    </body>
    </html>
    """


def fetch_analysis():
    response = requests.get(API_URL, timeout=60)
    response.raise_for_status()
    return response.json()


def initialize_stream_state():
    data = fetch_analysis()
    st.session_state.analysis_data = data
    st.session_state.live_case = data["top_risk_case"].copy()
    st.session_state.previous_case = data["top_risk_case"].copy()
    st.session_state.sim_case = data["top_risk_case"].copy()
    st.session_state.history = [
        {
            "cycle_window": "Now",
            "risk_score": float(data["top_risk_case"]["risk_score"]),
            "failure_probability": float(data["top_risk_case"]["lstm_failure_probability"]),
        }
    ]
    st.session_state.logs = []


def append_log(text: str, css_class: str = "log-info"):
    now = datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.insert(0, f'<span class="{css_class}">[{now}]</span> {text}')
    st.session_state.logs = st.session_state.logs[:12]


def simulate_case(case: dict):
    new_case = case.copy()

    risk_delta = random.uniform(-2.5, 3.5)
    prob_delta = random.uniform(-0.025, 0.03)
    anomaly_delta = random.uniform(-0.012, 0.012)

    new_case["risk_score"] = round(min(100, max(0, float(case["risk_score"]) + risk_delta)), 2)
    new_case["lstm_failure_probability"] = round(min(0.999, max(0.001, float(case["lstm_failure_probability"]) + prob_delta)), 3)
    new_case["anomaly_score"] = round(float(case["anomaly_score"]) + anomaly_delta, 4)

    if random.random() > 0.55:
        new_case["RUL"] = max(0, int(case["RUL"]) - 1)
    else:
        new_case["RUL"] = int(case["RUL"])

    return new_case


def update_stream_state():
    if st.session_state.live_case is None:
        initialize_stream_state()

    old_case = st.session_state.live_case.copy()
    new_case = simulate_case(old_case)

    st.session_state.previous_case = old_case
    st.session_state.live_case = new_case

    step_num = len(st.session_state.history)
    label = f"T+{step_num}"
    st.session_state.history.append(
        {
            "cycle_window": label,
            "risk_score": float(new_case["risk_score"]),
            "failure_probability": float(new_case["lstm_failure_probability"]),
        }
    )
    st.session_state.history = st.session_state.history[-12:]

    if new_case["risk_score"] >= 80:
        append_log(f"Critical mission risk detected for Unit {new_case['unit_number']}.", "log-danger")
    elif new_case["risk_score"] >= 50:
        append_log(f"Risk elevation detected for Unit {new_case['unit_number']}.", "log-warn")
    else:
        append_log(f"Telemetry stable within moderate bounds for Unit {new_case['unit_number']}.", "log-ok")

    append_log(f"LSTM failure probability updated to {new_case['lstm_failure_probability']:.3f}.", "log-info")

    if new_case["RUL"] == 0:
        append_log("Remaining useful life threshold reached.", "log-danger")

    st.session_state.sim_case = new_case.copy()


def apply_simulation(case: dict, payload_reduction: int, backup_on: bool, orientation_adjust: int):
    sim = case.copy()

    risk_reduction = payload_reduction * 0.9
    prob_reduction = payload_reduction * 0.006

    if backup_on:
        risk_reduction += 14
        prob_reduction += 0.08

    risk_reduction += orientation_adjust * 0.55
    prob_reduction += orientation_adjust * 0.004

    sim["risk_score"] = round(max(0, float(case["risk_score"]) - risk_reduction), 2)
    sim["lstm_failure_probability"] = round(max(0.001, float(case["lstm_failure_probability"]) - prob_reduction), 3)
    sim["anomaly_score"] = round(float(case["anomaly_score"]) + (risk_reduction * 0.0008), 4)
    sim["RUL"] = int(case["RUL"] + (1 if payload_reduction > 0 else 0) + (2 if backup_on else 0))

    return sim


def make_change_table(current_case: dict, previous_case: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "metric": "Risk Score",
                "previous": round(float(previous_case["risk_score"]), 2),
                "current": round(float(current_case["risk_score"]), 2),
                "change": round(float(current_case["risk_score"]) - float(previous_case["risk_score"]), 2),
            },
            {
                "metric": "Failure Probability",
                "previous": round(float(previous_case["lstm_failure_probability"]), 3),
                "current": round(float(current_case["lstm_failure_probability"]), 3),
                "change": round(float(current_case["lstm_failure_probability"]) - float(previous_case["lstm_failure_probability"]), 3),
            },
            {
                "metric": "Anomaly Score",
                "previous": round(float(previous_case["anomaly_score"]), 4),
                "current": round(float(current_case["anomaly_score"]), 4),
                "change": round(float(current_case["anomaly_score"]) - float(previous_case["anomaly_score"]), 4),
            },
        ]
    )


def home_view():
    left_sp, center_sp, right_sp = st.columns([1.1, 1.5, 1.1], gap="large")
    with center_sp:
        components.html(globe_html(), height=455)

    b1, b2, b3 = st.columns([1.3, 1, 1.3])
    with b2:
        if st.button("Run Analysis", key="run_analysis_home"):
            initialize_stream_state()
            st.session_state.page = "analysis"
            st.rerun()


def analysis_view():
    st.sidebar.title("⚙️ Simulation Controls")
    live_mode = st.sidebar.toggle("🔴 Live Streaming Mode", value=False)
    speed = st.sidebar.slider("Update Speed (seconds)", 1, 5, 2)

    st.sidebar.markdown("---")
    st.sidebar.subheader("🧪 What-If Simulator")
    payload_reduction = st.sidebar.slider("Reduce Payload Load (%)", 0, 30, 0, 5)
    backup_on = st.sidebar.toggle("Switch to Backup System", value=False)
    orientation_adjust = st.sidebar.slider("Adjust Orientation Level", 0, 10, 0, 1)

    if st.sidebar.button("Apply Scenario"):
        base = st.session_state.live_case if st.session_state.live_case is not None else st.session_state.analysis_data["top_risk_case"]
        st.session_state.sim_case = apply_simulation(base, payload_reduction, backup_on, orientation_adjust)
        append_log("Scenario simulation applied to operator console.", "log-ok")

    if st.sidebar.button("Reset Analysis"):
        initialize_stream_state()
        st.rerun()

    if st.session_state.analysis_data is None or st.session_state.live_case is None:
        initialize_stream_state()

    if live_mode:
        update_stream_state()

    data = st.session_state.analysis_data
    case = st.session_state.live_case
    previous_case = st.session_state.previous_case if st.session_state.previous_case else case
    sim_case = st.session_state.sim_case if st.session_state.sim_case else case

    explanation = data["explanation"]
    recommendations = data["recommendations"]

    inc_df = pd.DataFrame(explanation["top_risk_increasing_factors"])
    dec_df = pd.DataFrame(explanation["top_risk_decreasing_factors"])
    rec_df = pd.DataFrame(recommendations)
    risk_df = pd.DataFrame(st.session_state.history)
    change_df = make_change_table(case, previous_case)

    status_text, status_class = risk_label(float(case["risk_score"]))
    summary_text = build_summary(case, explanation, recommendations)

    st.markdown(
        f"""
        <div class="alert-banner">
            🚨 MISSION ALERT — Unit {case["unit_number"]} has entered {status_text} state.
            Immediate operator review recommended. LSTM failure probability: {case["lstm_failure_probability"]:.3f}.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, center, right = st.columns([1.08, 1.5, 1.08], gap="large")

    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">Mission Summary</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="status-pill {status_class}">{status_text}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="summary-box">{summary_text}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">System Logs</div>', unsafe_allow_html=True)
        st.subheader("🛰️ Mission Log")
        log_content = st.session_state.logs or ['<span class="log-info">[INIT]</span> Awaiting live telemetry updates.']
        st.markdown('<div class="system-log">' + "<br>".join(log_content) + "</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">Explainability</div>', unsafe_allow_html=True)
        st.subheader("🧠 Risk Drivers")
        st.dataframe(inc_df, use_container_width=True, hide_index=True)
        if not inc_df.empty:
            st.bar_chart(inc_df.set_index("feature")["contribution"], use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with center:
        components.html(globe_html(float(case["risk_score"])), height=455)
        st.markdown(
            f"""
            <div class="center-action">
                <div class="center-action-kicker">Recommended Next Action</div>
                <div class="center-action-title">{rec_df.iloc[0]["action"] if not rec_df.empty else "No action available"}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">Trend</div>', unsafe_allow_html=True)
        st.subheader("📈 Risk Trend")
        st.line_chart(risk_df.set_index("cycle_window")["risk_score"], use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">What-If Results</div>', unsafe_allow_html=True)
        st.subheader("🧪 Scenario Outcome")

        sim1, sim2, sim3 = st.columns(3)
        sim1.metric("Simulated Risk", f'{sim_case["risk_score"]:.2f}%')
        sim2.metric("Simulated Failure Prob.", f'{sim_case["lstm_failure_probability"]:.3f}')
        sim3.metric("Simulated RUL", sim_case["RUL"])

        base_vs_sim = pd.DataFrame(
            [
                {
                    "metric": "Risk Score",
                    "base": round(float(case["risk_score"]), 2),
                    "simulated": round(float(sim_case["risk_score"]), 2),
                    "change": round(float(sim_case["risk_score"]) - float(case["risk_score"]), 2),
                },
                {
                    "metric": "Failure Probability",
                    "base": round(float(case["lstm_failure_probability"]), 3),
                    "simulated": round(float(sim_case["lstm_failure_probability"]), 3),
                    "change": round(float(sim_case["lstm_failure_probability"]) - float(case["lstm_failure_probability"]), 3),
                },
                {
                    "metric": "RUL",
                    "base": int(case["RUL"]),
                    "simulated": int(sim_case["RUL"]),
                    "change": int(sim_case["RUL"]) - int(case["RUL"]),
                },
            ]
        )
        st.dataframe(base_vs_sim, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">Live Metrics</div>', unsafe_allow_html=True)
        st.subheader(f"📡 Unit {case['unit_number']}")
        r1, r2 = st.columns(2)
        r1.metric("Risk Score", f'{case["risk_score"]:.0f}%')
        r2.metric("RUL", case["RUL"])
        r3, r4 = st.columns(2)
        r3.metric("LSTM Prob.", f'{case["lstm_failure_probability"]:.3f}')
        r4.metric("Cycle", case["time_in_cycles"])
        r5, r6 = st.columns(2)
        r5.metric("Anomaly", f'{case["anomaly_score"]:.4f}')
        r6.metric("Flag", case["anomaly_flag"])
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">Subsystem Health</div>', unsafe_allow_html=True)
        st.subheader("🧩 Subsystems")
        s1, s2 = st.columns(2)
        with s1:
            st.markdown('<div class="subsystem-card"><div class="subsystem-title">Power Bus</div></div>', unsafe_allow_html=True)
            st.progress(min(100, max(1, int(100 - case["risk_score"]))))
            st.caption("Nominal stability degraded")
            st.markdown('<div class="subsystem-card"><div class="subsystem-title">Thermal Control</div></div>', unsafe_allow_html=True)
            st.progress(min(100, max(1, int(100 - case["risk_score"] * 0.8))))
            st.caption("Elevated instability")
        with s2:
            st.markdown('<div class="subsystem-card"><div class="subsystem-title">Telemetry Stream</div></div>', unsafe_allow_html=True)
            st.progress(min(100, max(1, int(65 + (1 - case["lstm_failure_probability"]) * 20))))
            st.caption("Signal quality acceptable")
            st.markdown('<div class="subsystem-card"><div class="subsystem-title">Backup Systems</div></div>', unsafe_allow_html=True)
            st.progress(88)
            st.caption("Available for takeover")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">What Changed</div>', unsafe_allow_html=True)
        st.subheader("📊 Change Analysis")
        st.dataframe(change_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    bottom_left, bottom_right = st.columns([1, 1], gap="large")

    with bottom_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">Risk-Decreasing Factors</div>', unsafe_allow_html=True)
        st.subheader("🧩 Stabilizing Signals")
        st.dataframe(dec_df, use_container_width=True, hide_index=True)
        if not dec_df.empty:
            dec_chart = dec_df.copy()
            dec_chart["magnitude"] = dec_chart["contribution"].abs()
            st.bar_chart(dec_chart.set_index("feature")["magnitude"], use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with bottom_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">Decision Layer</div>', unsafe_allow_html=True)
        st.subheader("⚙️ Recommended Actions")

        if not rec_df.empty:
            action_cols = st.columns(len(rec_df))
            for i, (_, row) in enumerate(rec_df.iterrows()):
                best = i == 0
                css_class = "action-card best" if best else "action-card"
                with action_cols[i]:
                    st.markdown(
                        f"""
                        <div class="{css_class}">
                            <div class="action-rank">{"Best Option" if best else f"Option {i+1}"}</div>
                            <div class="action-title">{row["action"]}</div>
                            <div class="action-row"><strong>Fuel Cost:</strong> {row["fuel_cost"]}</div>
                            <div class="action-row"><strong>Mission Impact:</strong> {row["mission_impact"]}</div>
                            <div class="action-row"><strong>Risk Reduction:</strong> {row["risk_reduction"]}</div>
                            <div class="action-row"><strong>Efficiency Score:</strong> <span class="{score_class(float(row["efficiency_score"]))}">{row["efficiency_score"]}</span></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        st.markdown("</div>", unsafe_allow_html=True)

    if live_mode:
        time.sleep(speed)
        st.rerun()


inject_css()
render_top_nav()

if st.session_state.page == "home":
    home_view()
else:
    analysis_view()