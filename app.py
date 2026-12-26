
import streamlit as st
import pandas as pd
import joblib
import sqlite3

from datetime import datetime
from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Predictive Maintenance | Industrial AI",
    page_icon="⚙️",
    layout="wide"
)

THRESHOLD = 0.2

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "predictions.db"
MODEL_PATH = BASE_DIR / "predictive_maintenance_model.pkl"


# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()


# ==========================================
# 3. DATABASE
# ==========================================

def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                machine_type TEXT,
                air_temperature REAL,
                process_temperature REAL,
                rotational_speed INTEGER,
                torque REAL,
                tool_wear INTEGER,
                failure_probability REAL,
                risk TEXT
            )
        """)


def save_prediction(record):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO predictions (
                date,
                machine_type,
                air_temperature,
                process_temperature,
                rotational_speed,
                torque,
                tool_wear,
                failure_probability,
                risk
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record["Date"],
            record["Machine Type"],
            record["Air Temperature (K)"],
            record["Process Temperature (K)"],
            record["Rotational Speed (rpm)"],
            record["Torque (Nm)"],
            record["Tool Wear (min)"],
            record["Failure Probability (%)"],
            record["Risk"]
        ))


def get_history():

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT
                id AS 'ID',
                date AS 'Date',
                machine_type AS 'Machine Type',
                air_temperature AS 'Air Temperature (K)',
                process_temperature AS 'Process Temperature (K)',
                rotational_speed AS 'Rotational Speed (rpm)',
                torque AS 'Torque (Nm)',
                tool_wear AS 'Tool Wear (min)',
                failure_probability AS 'Failure Probability (%)',
                risk AS 'Risk'
            FROM predictions
            ORDER BY id DESC
        """, conn)


def clear_history():

    with get_connection() as conn:
        conn.execute("DELETE FROM predictions")


initialize_database()


# ==========================================
# 4. CSS DESIGN
# ==========================================

st.markdown("""
<style>

    .stApp {
        background-color: #F4F7FB;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #142D4E;
        margin-bottom: 0;
    }

    .subtitle {
        color: #64748B;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #142D4E;
        font-size: 23px;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }

    footer {
        visibility: hidden;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. HEADER
# ==========================================

st.markdown(
    '<p class="main-title">⚙️ Predictive Maintenance</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Industrial Intelligence | Machine Failure Prediction</p>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("⚙️ Control Panel")

    st.write("Machine monitoring system")

    st.divider()

    st.markdown("### About this project")

    st.write(
        "An Artificial Intelligence application designed "
        "to estimate industrial machine failure risk "
        "using a Random Forest model."
    )

    st.divider()

    st.markdown("### Model information")

    st.write("**Algorithm:** Random Forest")
    st.write("**Decision threshold:** 20%")
    st.write("**Dataset:** AI4I 2020")
    st.write("**Framework:** Streamlit")

    st.divider()

    st.markdown("### Database information")

    st.write("**Database:** SQLite")
    st.write("**Storage:** Local database")

    st.divider()

    st.caption("Academic Machine Learning Project | S3AD")


# ==========================================
# 7. MACHINE INPUTS
# ==========================================

st.markdown(
    '<p class="section-title">Machine operating parameters</p>',
    unsafe_allow_html=True
)

st.write("Enter the current operating conditions of the machine.")

with st.form("machine_parameters"):

    col1, col2, col3 = st.columns(3)

    with col1:

        machine_type = st.selectbox(
            "Machine type",
            ["H", "L", "M"]
        )

        air_temp = st.number_input(
            "Air temperature (K)",
            min_value=290.0,
            max_value=310.0,
            value=300.0,
            step=0.1
        )

    with col2:

        process_temp = st.number_input(
            "Process temperature (K)",
            min_value=300.0,
            max_value=320.0,
            value=310.0,
            step=0.1
        )

        rotational_speed = st.number_input(
            "Rotational speed (rpm)",
            min_value=1000,
            max_value=3000,
            value=1500
        )

    with col3:

        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=0.5
        )

        tool_wear = st.number_input(
            "Tool wear (min)",
            min_value=0,
            max_value=300,
            value=100
        )

    submitted = st.form_submit_button(
        "🔍 ANALYZE MACHINE",
        use_container_width=True,
        type="primary"
    )


# ==========================================
# 8. PREDICTION
# ==========================================

if submitted:

    input_data = pd.DataFrame([{
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Type_L": 1 if machine_type == "L" else 0,
        "Type_M": 1 if machine_type == "M" else 0
    }])

    probability = model.predict_proba(input_data)[0][1]

    prediction = int(probability >= THRESHOLD)

    record = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Machine Type": machine_type,
        "Air Temperature (K)": air_temp,
        "Process Temperature (K)": process_temp,
        "Rotational Speed (rpm)": rotational_speed,
        "Torque (Nm)": torque,
        "Tool Wear (min)": tool_wear,
        "Failure Probability (%)": round(probability * 100, 2),
        "Risk": "HIGH" if prediction == 1 else "LOW"
    }

    save_prediction(record)

    st.session_state["last_prediction"] = record

    st.success("Prediction successfully saved in the database!")


# ==========================================
# 9. LATEST PREDICTION
# ==========================================

last_prediction = st.session_state.get("last_prediction")

if last_prediction:

    st.divider()

    st.markdown(
        '<p class="section-title">Machine health assessment</p>',
        unsafe_allow_html=True
    )

    probability_percent = last_prediction["Failure Probability (%)"]

    k1, k2, k3 = st.columns(3)

    k1.metric("Failure probability", f"{probability_percent:.2f}%")
    k2.metric("Decision threshold", f"{THRESHOLD * 100:.0f}%")
    k3.metric("Machine type", last_prediction["Machine Type"])

    st.write("### Risk level")

    st.progress(probability_percent / 100)

    if last_prediction["Risk"] == "HIGH":

        st.error("⚠️ HIGH RISK — Potential machine failure detected.")

        st.warning(
            "Recommended action: inspect the machine "
            "and check its operating conditions."
        )

    else:

        st.success("✅ LOW RISK — No failure detected by the model.")

        st.info(
            "Continue routine monitoring and preventive maintenance."
        )

    st.divider()

    st.markdown(
        '<p class="section-title">Operating conditions</p>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    a.metric("Air temperature", f'{last_prediction["Air Temperature (K)"]:.1f} K')
    b.metric("Process temperature", f'{last_prediction["Process Temperature (K)"]:.1f} K')
    c.metric("Rotational speed", f'{last_prediction["Rotational Speed (rpm)"]} rpm')

    d, e = st.columns(2)

    d.metric("Torque", f'{last_prediction["Torque (Nm)"]:.1f} Nm')
    e.metric("Tool wear", f'{last_prediction["Tool Wear (min)"]} min')


# ==========================================
# 10. FEATURE IMPORTANCE
# ==========================================

st.divider()

st.markdown(
    '<p class="section-title">Model feature importance</p>',
    unsafe_allow_html=True
)

if hasattr(model, "feature_importances_"):

    feature_names = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
        "Type L",
        "Type M"
    ]

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    st.bar_chart(importance_df.set_index("Feature"))

    st.caption(
        "Feature importance shows the relative contribution "
        "of each variable to the Random Forest model. "
        "It does not establish causality."
    )


# ==========================================
# 11. ANALYTICS DASHBOARD
# ==========================================

st.divider()

st.markdown(
    '<p class="section-title">📈 Industrial Analytics Dashboard</p>',
    unsafe_allow_html=True
)

history_df = get_history()

if not history_df.empty:

    history_df["Date"] = pd.to_datetime(
        history_df["Date"],
        errors="coerce"
    )

    history_df = history_df.dropna(subset=["Date"])

    st.subheader("Analysis filters")

    # Machine type filter
    available_types = sorted(
        history_df["Machine Type"].dropna().unique().tolist()
    )

    selected_types = st.multiselect(
        "Machine type",
        options=available_types,
        default=available_types
    )

    # Risk filter
    selected_risks = st.multiselect(
        "Risk level",
        options=["LOW", "HIGH"],
        default=["LOW", "HIGH"]
    )

    # Date filter
    min_date = history_df["Date"].min().date()
    max_date = history_df["Date"].max().date()

    date_col1, date_col2 = st.columns(2)

    with date_col1:
        start_date = st.date_input(
            "Start date",
            value=min_date,
            min_value=min_date,
            max_value=max_date
        )

    with date_col2:
        end_date = st.date_input(
            "End date",
            value=max_date,
            min_value=min_date,
            max_value=max_date
        )

    if start_date > end_date:

        st.error("The start date must be before the end date.")
        filtered_df = pd.DataFrame()

    else:

        filtered_df = history_df[
            (history_df["Machine Type"].isin(selected_types)) &
            (history_df["Risk"].isin(selected_risks)) &
            (history_df["Date"].dt.date >= start_date) &
            (history_df["Date"].dt.date <= end_date)
        ].copy()

    if not filtered_df.empty:

        # ======================================
        # 11.1 KPIs
        # ======================================

        total = len(filtered_df)

        high_count = (
            filtered_df["Risk"] == "HIGH"
        ).sum()

        average_probability = (
            filtered_df["Failure Probability (%)"].mean()
        )

        max_probability = (
            filtered_df["Failure Probability (%)"].max()
        )

        st.subheader("Key performance indicators")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total analyses", total)
        c2.metric("High risk alerts", int(high_count))
        c3.metric("Average probability", f"{average_probability:.2f}%")
        c4.metric("Maximum probability", f"{max_probability:.2f}%")

        # ======================================
        # 11.2 PROBABILITY EVOLUTION
        # ======================================

        st.divider()

        st.subheader("Failure probability evolution")

        chronological_df = filtered_df.sort_values("Date").copy()

        chronological_df["Analysis"] = chronological_df.apply(
            lambda row: (
                f"#{int(row['ID'])} | "
                f"{row['Date'].strftime('%d/%m/%Y %H:%M:%S')}"
            ),
            axis=1
        )

        probability_chart = chronological_df.set_index("Analysis")[
            ["Failure Probability (%)"]
        ]

        st.line_chart(probability_chart)

        st.caption(
            "Each point represents an individual machine analysis. "
            "The horizontal axis identifies the analysis and its date."
        )

        # ======================================
        # 11.3 RISK DISTRIBUTION
        # ======================================

        st.divider()

        st.subheader("Risk distribution")

        risk_counts = (
            filtered_df["Risk"]
            .value_counts()
            .reindex(["LOW", "HIGH"], fill_value=0)
        )

        st.bar_chart(
            pd.DataFrame({
                "Number of analyses": risk_counts
            })
        )

        # ======================================
        # 11.4 MACHINE TYPE COMPARISON
        # ======================================

        st.divider()

        st.subheader("Analyses by machine type")

        machine_counts = (
            filtered_df["Machine Type"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(
            pd.DataFrame({
                "Number of analyses": machine_counts
            })
        )

        # ======================================
        # 11.5 AVERAGE PROBABILITY BY TYPE
        # ======================================

        st.divider()

        st.subheader("Average failure probability by machine type")

        average_by_type = (
            filtered_df.groupby("Machine Type")[
                "Failure Probability (%)"
            ].mean()
        )

        st.bar_chart(
            pd.DataFrame({
                "Average probability (%)": average_by_type
            })
        )

        # ======================================
        # 11.6 RISK ALERTS BY MACHINE TYPE
        # ======================================

        st.divider()

        st.subheader("Risk alerts by machine type")

        risk_by_type = pd.crosstab(
            filtered_df["Machine Type"],
            filtered_df["Risk"]
        )

        risk_by_type = risk_by_type.reindex(
            columns=["LOW", "HIGH"],
            fill_value=0
        )

        st.bar_chart(risk_by_type)

    else:

        st.warning(
            "No analyses found for the selected filters."
        )

    # ======================================
    # 12. PREDICTION HISTORY
    # ======================================

    st.divider()

    st.markdown(
        '<p class="section-title">📊 Prediction History</p>',
        unsafe_allow_html=True
    )

    st.dataframe(
        history_df.sort_values("ID", ascending=False),
        use_container_width=True,
        hide_index=True
    )

    export_df = history_df.copy()

    export_df["Date"] = export_df["Date"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    csv = export_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="📥 Download history (CSV)",
        data=csv,
        file_name="predictive_maintenance_history.csv",
        mime="text/csv",
        use_container_width=True
    )

    if st.button("🗑️ Clear history"):

        clear_history()

        if "last_prediction" in st.session_state:
            del st.session_state["last_prediction"]

        st.success("Database history successfully cleared.")

        st.rerun()

else:

    st.info(
        "No predictions recorded yet. "
        "Analyze a machine to generate analytics."
    )


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "Predictive Maintenance | Machine Learning Project | AI4I 2020 Dataset"
)

st.caption(
    "Disclaimer: Predictions are estimates from a model trained "
    "on synthetic data. They are not a substitute for industrial "
    "safety procedures or expert inspection."
)
