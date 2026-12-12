
import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Industrial AI | Predictive Maintenance",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "ai4i2020.csv")
RF_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "machine_failure_model.pkl"
)
ANOMALY_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "anomaly_detection_model.pkl"
)

# ============================================================
# 2. PROFESSIONAL DARK THEME
# ============================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #0B1120;
    color: #E2E8F0;
}

/* Content width and spacing */
.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Headings */
h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

h1 {
    letter-spacing: -1px;
}

/* Normal text */
p, label, .stMarkdown {
    color: #CBD5E1;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #F8FAFC !important;
}

/* KPI cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172338, #111C2F);
    border: 1px solid #263B57;
    border-radius: 14px;
    padding: 20px;
    min-height: 115px;
}

/* KPI values */
[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
    font-weight: 800;
}

/* KPI labels */
[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: #0284C7;
    color: white;
    border: 1px solid #0EA5E9;
    border-radius: 9px;
    font-weight: 600;
    min-height: 43px;
    transition: 0.2s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #0369A1;
    color: white;
    border-color: #38BDF8;
}

/* Input containers */
[data-baseweb="input"],
[data-baseweb="select"] {
    border-radius: 8px;
}

/* Cards / containers */
div[data-testid="stForm"] {
    background: #111C2F;
    border: 1px solid #263B57;
    border-radius: 14px;
    padding: 22px;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #263449;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. LOAD DATA AND MODELS
# ============================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    rf_model = joblib.load(RF_MODEL_PATH)
    anomaly_model = joblib.load(ANOMALY_MODEL_PATH)

    return rf_model, anomaly_model


try:
    df = load_data()
    rf_model, anomaly_model = load_models()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# ============================================================
# 4. COMMON CHART STYLE
# ============================================================

def style_chart(fig, height=400):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111C2F",
        plot_bgcolor="#111C2F",
        font=dict(
            family="Arial",
            color="#CBD5E1",
            size=12
        ),
        title_font=dict(
            size=18,
            color="#F8FAFC"
        ),
        height=height,
        margin=dict(l=20, r=20, t=65, b=30),
        legend=dict(
            bgcolor="rgba(0,0,0,0)"
        )
    )

    fig.update_xaxes(
        gridcolor="#263449",
        zerolinecolor="#263449"
    )

    fig.update_yaxes(
        gridcolor="#263449",
        zerolinecolor="#263449"
    )

    return fig


# ============================================================
# 5. APPLICATION HEADER
# ============================================================

st.markdown("""
# 🏭 Industrial Predictive Maintenance

### AI-Powered Machine Health Monitoring Platform

Monitor industrial sensor data, predict potential machine failures,
and identify unusual equipment behaviour using machine learning.
""")

st.caption(
    "AI4I 2020 DATASET  |  RANDOM FOREST  |  ISOLATION FOREST  |  STREAMLIT"
)

st.divider()


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("""
# 🏭 Industrial AI

**Predictive Maintenance System**

---
""")

st.sidebar.markdown("### NAVIGATION")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard Overview",
        "Machine Failure Prediction",
        "Anomaly Detection",
        "Model Performance"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown("### SYSTEM INFORMATION")

st.sidebar.success("Models loaded successfully")

st.sidebar.markdown("""
**Prediction Engine**

Random Forest

**Anomaly Engine**

Isolation Forest

**Dataset**

AI4I 2020
""")

st.sidebar.divider()

st.sidebar.caption("Industrial AI Monitoring Platform | 2026")


# ============================================================
# 7. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    st.header("System Overview")

    st.caption(
        "Monitor machine records, failure distribution and sensor behaviour."
    )

    total_machines = len(df)

    failure_count = int(df["Machine failure"].sum())

    normal_count = total_machines - failure_count

    failure_rate = failure_count / total_machines * 100

    # KPI cards

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{total_machines:,}"
    )

    col2.metric(
        "Normal Records",
        f"{normal_count:,}"
    )

    col3.metric(
        "Failure Records",
        f"{failure_count:,}"
    )

    col4.metric(
        "Failure Rate",
        f"{failure_rate:.2f}%"
    )

    st.divider()

    # Failure distribution

    left, right = st.columns([1, 1])

    with left:

        st.subheader("Machine Failure Distribution")

        failure_data = pd.DataFrame({
            "Status": ["Normal", "Failure"],
            "Count": [normal_count, failure_count]
        })

        fig = px.pie(
            failure_data,
            names="Status",
            values="Count",
            hole=0.65,
            color="Status",
            color_discrete_map={
                "Normal": "#0EA5E9",
                "Failure": "#F43F5E"
            }
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label",
            hole=0.65
        )

        fig = style_chart(fig)

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Machine Type Distribution")

        type_data = (
            df["Type"]
            .value_counts()
            .rename_axis("Machine Type")
            .reset_index(name="Count")
        )

        fig = px.bar(
            type_data,
            x="Machine Type",
            y="Count",
            color="Machine Type",
            color_discrete_sequence=[
                "#0EA5E9",
                "#8B5CF6",
                "#14B8A6"
            ],
            text="Count"
        )

        fig.update_traces(
            textposition="outside"
        )

        fig = style_chart(fig)

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Sensor analytics

    st.subheader("Sensor Analytics")

    sensor = st.selectbox(
        "Select Sensor Parameter",
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]
    )

    sensor_fig = px.histogram(
        df,
        x=sensor,
        color="Machine failure",
        barmode="overlay",
        opacity=0.75,
        color_discrete_map={
            0: "#0EA5E9",
            1: "#F43F5E"
        },
        labels={
            "Machine failure": "Machine Failure"
        },
        title=f"Distribution of {sensor}"
    )

    sensor_fig = style_chart(sensor_fig)

    st.plotly_chart(
        sensor_fig,
        use_container_width=True
    )

    # Dataset preview

    with st.expander("View Dataset Records"):

        st.dataframe(
            df.head(20),
            use_container_width=True
        )


# ============================================================
# 8. MACHINE FAILURE PREDICTION
# ============================================================

elif page == "Machine Failure Prediction":

    st.header("Machine Failure Prediction")

    st.caption(
        "Enter machine sensor readings to estimate potential failure risk."
    )

    st.info(
        "The Random Forest model uses six sensor and machine features."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Machine Information")

            machine_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"]
            )

            air_temperature = st.number_input(
                "Air Temperature (K)",
                min_value=295.0,
                max_value=305.0,
                value=300.0,
                step=0.1
            )

            process_temperature = st.number_input(
                "Process Temperature (K)",
                min_value=305.0,
                max_value=315.0,
                value=310.0,
                step=0.1
            )

        with col2:

            st.markdown("#### Operating Parameters")

            rotational_speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=1000,
                max_value=3000,
                value=1500
            )

            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=80.0,
                value=40.0,
                step=0.1
            )

            tool_wear = st.number_input(
                "Tool Wear (minutes)",
                min_value=0,
                max_value=300,
                value=100
            )

        submitted = st.form_submit_button(
            "⚙ Predict Machine Failure",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature [K]": air_temperature,
            "Process temperature [K]": process_temperature,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }])

        probability = rf_model.predict_proba(
            input_data
        )[0][1]

        threshold = 0.30

        st.divider()

        st.subheader("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        result_col1.metric(
            "Estimated Failure Probability",
            f"{probability * 100:.2f}%"
        )

        result_col2.metric(
            "Operating Threshold",
            f"{threshold * 100:.0f}%"
        )

        # Probability gauge

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={"suffix": "%"},
                title={"text": "Estimated Failure Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#38BDF8"},
                    "bgcolor": "#172338",
                    "steps": [
                        {
                            "range": [0, 30],
                            "color": "#164E63"
                        },
                        {
                            "range": [30, 60],
                            "color": "#854D0E"
                        },
                        {
                            "range": [60, 100],
                            "color": "#7F1D1D"
                        }
                    ],
                    "threshold": {
                        "line": {"color": "#F8FAFC", "width": 4},
                        "thickness": 0.8,
                        "value": 30
                    }
                }
            )
        )

        gauge = style_chart(gauge, height=320)

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

        if probability >= threshold:

            st.error(
                "⚠ POTENTIAL FAILURE RISK DETECTED. "
                "Inspect the machine and investigate its sensor readings."
            )

        else:

            st.success(
                "✓ NO ELEVATED FAILURE RISK DETECTED "
                "AT THE SELECTED THRESHOLD."
            )

        st.caption(
            "Model-estimated probability, not a calibrated real-world "
            "failure probability or guarantee of machine condition. "
            "The 0.30 threshold is experimental."
        )


# ============================================================
# 9. ANOMALY DETECTION
# ============================================================

elif page == "Anomaly Detection":

    st.header("Machine Sensor Anomaly Detection")

    st.caption(
        "Identify unusual sensor behaviour using the Isolation Forest model."
    )

    st.info(
        "An anomaly indicates an unusual sensor pattern, "
        "not necessarily a confirmed machine failure."
    )

    with st.form("anomaly_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Machine Information")

            a_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"]
            )

            a_air = st.number_input(
                "Air Temperature (K)",
                value=300.0,
                key="a_air"
            )

            a_process = st.number_input(
                "Process Temperature (K)",
                value=310.0,
                key="a_process"
            )

        with col2:

            st.markdown("#### Operating Parameters")

            a_speed = st.number_input(
                "Rotational Speed (rpm)",
                value=1500,
                key="a_speed"
            )

            a_torque = st.number_input(
                "Torque (Nm)",
                value=40.0,
                key="a_torque"
            )

            a_wear = st.number_input(
                "Tool Wear (minutes)",
                value=100,
                key="a_wear"
            )

        anomaly_submit = st.form_submit_button(
            "🔍 Check Sensor Anomaly",
            use_container_width=True
        )

    if anomaly_submit:

        anomaly_input = pd.DataFrame([{
            "Type": a_type,
            "Air temperature [K]": a_air,
            "Process temperature [K]": a_process,
            "Rotational speed [rpm]": a_speed,
            "Torque [Nm]": a_torque,
            "Tool wear [min]": a_wear
        }])

        result = anomaly_model.predict(
            anomaly_input
        )[0]

        score = anomaly_model.decision_function(
            anomaly_input
        )[0]

        st.divider()

        st.subheader("Anomaly Detection Results")

        score_col, status_col = st.columns(2)

        score_col.metric(
            "Anomaly Decision Score",
            f"{score:.4f}"
        )

        if result == -1:

            status_col.metric(
                "Sensor Status",
                "Anomaly Detected"
            )

            st.warning(
                "⚠ UNUSUAL SENSOR PATTERN DETECTED. "
                "Further machine inspection is recommended."
            )

        else:

            status_col.metric(
                "Sensor Status",
                "Normal Pattern"
            )

            st.success(
                "✓ NO ANOMALY DETECTED BY THE CURRENT MODEL."
            )

        st.caption(
            "Isolation Forest decision scores below zero indicate "
            "anomalies under the trained model's decision rule. "
            "An anomaly is not necessarily a machine failure."
        )


# ============================================================
# 10. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.header("Machine Learning Performance")

    st.caption(
        "Evaluation results from the held-out test dataset."
    )

    # Random Forest

    st.subheader("Random Forest — Failure Prediction")

    rf_metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Failure Precision",
            "Failure Recall",
            "Failure F1-score",
            "PR-AUC",
            "ROC-AUC"
        ],
        "Score": [
            0.9785,
            0.692,
            0.662,
            0.677,
            0.7556,
            0.9699
        ]
    })

    st.dataframe(
        rf_metrics.style.format({
            "Score": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "These Random Forest metrics use the default 0.50 threshold. "
        "The prediction page currently uses 0.30."
    )

    # Threshold comparison

    st.subheader("Classification Threshold Analysis")

    threshold_data = pd.DataFrame({
        "Threshold": [0.5, 0.4, 0.3, 0.2, 0.1],
        "Precision": [0.692, 0.600, 0.518, 0.383, 0.295],
        "Recall": [0.662, 0.750, 0.838, 0.868, 0.941],
        "F1-score": [0.677, 0.667, 0.640, 0.532, 0.449]
    })

    fig = px.line(
        threshold_data,
        x="Threshold",
        y=["Precision", "Recall", "F1-score"],
        markers=True,
        title="Precision, Recall and F1-score"
    )

    fig = style_chart(fig)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Isolation Forest

    st.divider()

    st.subheader("Isolation Forest — Anomaly Detection")

    anomaly_metrics = pd.DataFrame({
        "Metric": [
            "Failure Precision",
            "Failure Recall",
            "Failure F1-score",
            "Anomaly Percentage"
        ],
        "Score": [
            0.0685,
            0.7500,
            0.1256,
            37.20
        ]
    })

    st.dataframe(
        anomaly_metrics,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Isolation Forest flags 37.2% of test records as anomalous. "
        "Its current precision against failure labels is low. "
        "Treat its output as an exploratory sensor anomaly indicator, "
        "not a confirmed failure alarm."
    )


# ============================================================
# 11. FOOTER
# ============================================================

st.divider()

footer_col1, footer_col2 = st.columns(2)

with footer_col1:

    st.caption(
        "🏭 INDUSTRIAL PREDICTIVE MAINTENANCE"
    )

with footer_col2:

    st.caption(
        "Python | Scikit-learn | Random Forest | "
        "Isolation Forest | Streamlit | Plotly"
    )
