
# ============================================
# AI NETWORK SECURITY MONITORING DASHBOARD
# ============================================

import streamlit as st
import pandas as pd

# Configure dashboard
st.set_page_config(
    page_title="AI Network Security Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# Dashboard heading
st.title("🛡️ AI Network Security Dashboard")

st.write(
    "Explainable and Uncertainty-Aware "
    "Network Anomaly Detection System"
)

st.caption(
    "Research prototype | Analysis of saved network "
    "traffic predictions, not live network monitoring"
)

st.divider()

# ============================================
# LOAD SECURITY REPORTS
# ============================================

@st.cache_data
def load_data():
    alerts = pd.read_csv("security_alert_triage.csv")
    all_records = pd.read_csv("mc_dropout_alerts.csv")
    return alerts, all_records


try:
    alerts, all_records = load_data()

except (FileNotFoundError, pd.errors.EmptyDataError) as error:
    st.error(f"Unable to load security reports: {error}")
    st.stop()

# ============================================
# SECURITY OVERVIEW
# ============================================

st.header("Security Overview")

total_records = len(all_records)

high_alerts = (
    alerts["priority"] == "P1 - High"
).sum()

review_alerts = (
    alerts["priority"] == "P2 - Review"
).sum()

monitor_records = total_records - len(alerts)

# Display dashboard metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Network Records", f"{total_records:,}")
col2.metric("High Priority Alerts", f"{high_alerts:,}")
col3.metric("Review Alerts", f"{review_alerts:,}")
col4.metric("Monitor", f"{monitor_records:,}")

st.divider()

# ============================================
# SECURITY ALERT TABLE
# ============================================

st.header("Security Alert Investigation")

priority_filter = st.selectbox(
    "Filter alerts by priority",
    ["All Alerts", "P1 - High", "P2 - Review"]
)

if priority_filter == "All Alerts":
    filtered_alerts = alerts
else:
    filtered_alerts = alerts[
        alerts["priority"] == priority_filter
    ]

st.write(f"Showing {len(filtered_alerts):,} alerts")

st.dataframe(
    filtered_alerts,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Priorities are experimental model-generated "
    "investigation recommendations, not confirmed incidents."
)

st.divider()


# ============================================
# STEP 16.4: INTERACTIVE SECURITY ANALYTICS
# ============================================

st.header("Interactive Security Analytics")

# Calculate current priority distribution
priority_summary = pd.DataFrame({
    "Priority": ["P1 - High", "P2 - Review", "Monitor"],
    "Records": [
        int(high_alerts),
        int(review_alerts),
        int(monitor_records)
    ]
})

# Display two charts side by side
chart1, chart2 = st.columns(2)

with chart1:
    st.subheader("All Network Records")

    st.bar_chart(
        priority_summary.set_index("Priority")["Records"]
    )

with chart2:
    st.subheader("Alerts Requiring Investigation")

    st.bar_chart(
        priority_summary.iloc[:2]
        .set_index("Priority")["Records"]
    )

st.divider()

# ============================================
# ATTACK PROBABILITY VS UNCERTAINTY
# ============================================

st.subheader("Attack Probability vs Uncertainty")

st.write(
    "Explore how attack predictions and uncertainty "
    "vary across security alerts."
)

if not filtered_alerts.empty:
    st.scatter_chart(
        filtered_alerts,
        x="attack_probability",
        y="uncertainty_std",
        color="priority"
    )
else:
    st.info("No alerts match the selected priority.")

st.caption(
    "Each point represents one network record. "
    "Higher uncertainty means predictions varied "
    "more during Monte Carlo Dropout inference."
)

st.divider()

# ============================================
# STEP 16.5: SHAP EXPLAINABLE AI DASHBOARD
# ============================================

from pathlib import Path

st.header("Explainable AI (SHAP)")

st.write(
    "Understand which network traffic features "
    "influenced the AI model's predictions."
)

# Choose an explanation type
explanation_type = st.selectbox(
    "Select SHAP Explanation",
    [
        "Overall Feature Importance",
        "Individual Attack Explanation"
    ]
)

# ============================================
# OVERALL FEATURE IMPORTANCE
# ============================================

if explanation_type == "Overall Feature Importance":

    st.subheader("Most Influential Network Features")

    chart_path = Path("shap_feature_importance.png")

    if chart_path.exists():
        st.image(
            str(chart_path),
            width="stretch"
        )

        st.info(
            "This chart ranks network features by their "
            "average absolute SHAP contribution across "
            "20 sampled test records."
        )
    else:
        st.warning("SHAP feature importance chart not found.")

# ============================================
# INDIVIDUAL ATTACK EXPLANATION
# ============================================

else:

    st.subheader("Individual Network Attack Explanation")

    chart_path = Path("shap_individual_attack.png")

    if chart_path.exists():
        st.image(
            str(chart_path),
            width="stretch"
        )

        st.write(
            "Red bars increase the model's attack score. "
            "Blue bars decrease the attack score."
        )

        st.caption(
            "This is the previously generated explanation "
            "for network record 7083, not a dynamically "
            "selected alert."
        )
    else:
        st.warning("Individual SHAP explanation chart not found.")

st.caption(
    "SHAP contributions explain the model's raw output "
    "(logits), not direct changes in attack probability."
)

st.divider()


# ============================================
# STEP 16.6: INTERACTIVE ALERT INVESTIGATION
# ============================================

st.header("Individual Alert Investigation")

st.write(
    "Select a network record to review its attack "
    "probability, uncertainty, and investigation priority."
)

if not filtered_alerts.empty:

    # Select a specific network record
    selected_record = st.selectbox(
        "Select Network Record",
        filtered_alerts["record_id"].astype(int).tolist(),
        format_func=lambda x: f"Network Record {x}"
    )

    # Retrieve selected alert information
    selected_alert = filtered_alerts[
        filtered_alerts["record_id"] == selected_record
    ].iloc[0]

    st.subheader(f"Network Record {selected_record}")

    # Display key investigation metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Attack Probability",
        f"{selected_alert['attack_probability']:.2%}"
    )

    col2.metric(
        "Prediction Uncertainty",
        f"{selected_alert['uncertainty_std']:.6f}"
    )

    col3.metric(
        "Alert Priority",
        selected_alert["priority"]
    )

    st.divider()

    # Prediction uncertainty range
    st.subheader("Prediction Uncertainty Range")

    st.write(
        f"5th Percentile: "
        f"{selected_alert['probability_p05']:.2%}"
    )

    st.write(
        f"95th Percentile: "
        f"{selected_alert['probability_p95']:.2%}"
    )

    st.caption(
        "These percentiles summarize variation across "
        "Monte Carlo Dropout predictions. They are not "
        "calibrated statistical confidence intervals."
    )

    # Investigation recommendations
    st.subheader("Security Analyst Assessment")

    st.write(
        "**Triage Reason:**",
        selected_alert["triage_reason"]
    )

    st.write(
        "**Recommended Action:**",
        selected_alert["recommended_action"]
    )

else:
    st.info("No alerts available for investigation.")

st.divider()


# ============================================
# STEP 16.7: EXPORT SECURITY ALERT REPORTS
# ============================================

st.header("Export Security Investigation Report")

st.write(
    "Download the currently filtered security alerts "
    "for further investigation or documentation."
)

# Convert filtered alerts to CSV
csv_data = filtered_alerts.to_csv(
    index=False
).encode("utf-8")

# Download button
st.download_button(
    label="Download Security Alert Report (CSV)",
    data=csv_data,
    file_name="security_investigation_report.csv",
    mime="text/csv"
)

st.caption(
    f"Export contains {len(filtered_alerts):,} "
    "network records matching your selected priority filter."
)

st.divider()

st.success("Security monitoring dashboard loaded successfully!")

