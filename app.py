import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ForgeSense | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# LOAD MODEL FILES
# =========================================================

@st.cache_resource
def load_model_files():
    model = joblib.load("predictive_maintenance_model.pkl")
    preprocessor = joblib.load(
        "predictive_maintenance_preprocessor.pkl"
    )
    config = joblib.load(
        "predictive_maintenance_config.pkl"
    )

    return model, preprocessor, config


model, preprocessor, config = load_model_files()


# =========================================================
# SHAP EXPLAINER
# =========================================================

@st.cache_resource
def create_explainer(_model):
    return shap.TreeExplainer(_model)


explainer = create_explainer(model)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    /* =====================================================
       GLOBAL PAGE
       ===================================================== */

    .stApp {
        background-color: #f4f6f8;
    }

    .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }


    /* =====================================================
       HEADER
       ===================================================== */

    .main-header {
        background: #17212b;
        padding: 22px 28px;
        border-radius: 10px;
        margin-bottom: 18px;
        border: 1px solid #273442;
    }

    .brand-name {
        font-size: 30px;
        font-weight: 700;
        color: #ffffff !important;
        margin: 0;
    }

    .brand-subtitle {
        font-size: 14px;
        color: #c7d0d9 !important;
        margin-top: 5px;
    }


    /* =====================================================
       NORMAL TEXT
       ===================================================== */

    .stApp p,
    .stApp label,
    .stApp span,
    .stApp div {
        color: #17212b;
    }

    .stCaption,
    .stCaption p {
        color: #5c6670 !important;
    }


    /* =====================================================
       HEADINGS
       ===================================================== */

    h1, h2, h3, h4 {
        color: #17212b !important;
    }


    /* =====================================================
       BUTTON
       ===================================================== */

    .stButton > button {
        width: 100%;
        height: 46px;
        border-radius: 7px;
        border: none;
        background-color: #17212b;
        color: #ffffff !important;
        font-weight: 700;
        font-size: 15px;
    }

    .stButton > button:hover {
        background-color: #273442;
        color: #ffffff !important;
    }


    /* =====================================================
       PREDICTION PERCENTAGE
       ===================================================== */

    .probability-label {
        font-size: 13px;
        font-weight: 600;
        color: #5c6670 !important;
        margin-bottom: 2px;
    }

    .probability-value {
        font-size: 42px;
        line-height: 1.1;
        font-weight: 800;
        color: #111827 !important;
        margin: 0 0 14px 0;
    }


    /* =====================================================
       RISK BADGES
       ===================================================== */

    .risk-high {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        background-color: #fde8e7;
        color: #b42318 !important;
        font-weight: 700;
        font-size: 13px;
    }

    .risk-medium {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        background-color: #fff3d6;
        color: #8a5a00 !important;
        font-weight: 700;
        font-size: 13px;
    }

    .risk-low {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        background-color: #e5f4ea;
        color: #176b3a !important;
        font-weight: 700;
        font-size: 13px;
    }


    /* =====================================================
       METRIC CARDS
       ===================================================== */

    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #d9dee3;
        border-radius: 8px;
        padding: 14px 16px;
    }

    [data-testid="stMetricLabel"] {
        color: #5c6670 !important;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #17212b !important;
        font-weight: 750;
    }


    /* =====================================================
       CONTAINERS
       ===================================================== */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border-radius: 10px;
    }


    /* =====================================================
       INFO BOX
       ===================================================== */

    [data-testid="stAlert"] p {
        color: #17212b !important;
    }


    /* =====================================================
       SELECTBOX / INPUTS
       ===================================================== */

    [data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #17212b !important;
    }

    input {
        color: #17212b !important;
        background-color: #ffffff !important;
    }


    /* =====================================================
       SHAP SECTION
       ===================================================== */

    .shap-description {
        color: #5c6670 !important;
        font-size: 13px;
        margin-bottom: 8px;
    }


    /* =====================================================
       FOOTER
       ===================================================== */

    .footer {
        text-align: center;
        color: #6b7280 !important;
        font-size: 12px;
        padding: 20px 0 5px 0;
    }

    .footer strong {
        color: #17212b !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# HEADER
# =========================================================
st.markdown(
    """
    <div class="main-header">
        <div class="brand-name">⚙ ForgeSense</div>
        <div class="brand-subtitle">
            Predictive Maintenance | Machine Failure Monitoring System
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# DESCRIPTION
# =========================================================

st.markdown(
    """
    Estimate machine failure risk from current operating
    conditions and identify the factors influencing the prediction.
    """
)

st.write("")


# =========================================================
# MAIN TWO COLUMN LAYOUT
# =========================================================

left_column, right_column = st.columns(
    [0.85, 1.15],
    gap="large"
)


# =========================================================
# VARIABLES USED OUTSIDE THE BUTTON
# =========================================================

predict_button = False

machine_type = "L"
air_temperature = 298.0
process_temperature = 308.0
rotational_speed = 1500
torque = 40.0
tool_wear = 100


# =========================================================
# LEFT COLUMN — MACHINE INPUTS
# =========================================================

with left_column:

    with st.container(border=True):

        st.subheader("Machine Details")

        st.write("Enter the current operating conditions.")

        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"],
            index=0
        )

        air_temperature = st.number_input(
            "Air Temperature (K)",
            min_value=250.0,
            max_value=350.0,
            value=298.0,
            step=0.1
        )

        process_temperature = st.number_input(
            "Process Temperature (K)",
            min_value=250.0,
            max_value=400.0,
            value=308.0,
            step=0.1
        )

        rotational_speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=500,
            max_value=4000,
            value=1500,
            step=10
        )

        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=0.5
        )

        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0,
            max_value=300,
            value=100,
            step=5
        )

        st.write("")

        predict_button = st.button(
            "🔍 Predict Failure",
            use_container_width=True
        )


# =========================================================
# RIGHT COLUMN — PREDICTION
# =========================================================

with right_column:

    if predict_button:

        # =================================================
        # INPUT DATA
        # =================================================

        input_data = pd.DataFrame({
            "Type": [machine_type],

            "Air temperature [K]": [
                air_temperature
            ],

            "Process temperature [K]": [
                process_temperature
            ],

            "Rotational speed [rpm]": [
                rotational_speed
            ],

            "Torque [Nm]": [
                torque
            ],

            "Tool wear [min]": [
                tool_wear
            ]
        })


        # =================================================
        # FEATURE ENGINEERING
        # =================================================

        input_data["Temperature Difference"] = (
            input_data["Process temperature [K]"]
            -
            input_data["Air temperature [K]"]
        )

        input_data["Torque_Speed"] = (
            input_data["Torque [Nm]"]
            *
            input_data["Rotational speed [rpm]"]
        )


        # =================================================
        # PREPROCESSING
        # =================================================

        processed_data = preprocessor.transform(
            input_data
        )


        # =================================================
        # MODEL PREDICTION
        # =================================================

        probability = model.predict_proba(
            processed_data
        )[0, 1]

        probability_percentage = probability * 100

        threshold = config.get(
            "threshold",
            0.35
        )


        if probability >= threshold:
            prediction = "Machine Failure Risk"
        else:
            prediction = "No Failure Risk"


        # =================================================
        # RISK LEVEL
        # =================================================

        if probability < 0.15:

            risk = "Low"
            risk_class = "risk-low"

            action = (
                "Continue normal monitoring."
            )

        elif probability < 0.35:

            risk = "Medium"
            risk_class = "risk-medium"

            action = (
                "Increase monitoring and "
                "schedule inspection."
            )

        else:

            risk = "High"
            risk_class = "risk-high"

            action = (
                "Schedule immediate machine inspection."
            )


        # =================================================
        # PREDICTION RESULT
        # =================================================

        with st.container(border=True):

            st.subheader("Prediction Result")

            st.markdown(
                """
                <div class="probability-label">
                    Failure Probability
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="probability-value">
                    {probability_percentage:.2f}%
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <span class="{risk_class}">
                    {risk.upper()} RISK
                </span>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            st.markdown(
                f"""
                **Prediction:** {prediction}
                """
            )

            st.info(
                f"**Recommended Action:** {action}"
            )


        # =================================================
        # SHAP EXPLANATION
        # =================================================

        with st.container(border=True):

            st.subheader(
                "Factors Affecting This Prediction"
            )

            st.markdown(
                """
                <div class="shap-description">
                    The chart shows which machine conditions
                    contributed most to the predicted failure risk.
                </div>
                """,
                unsafe_allow_html=True
            )


            # =================================================
            # SHAP VALUES
            # =================================================

            shap_output = explainer.shap_values(
                processed_data
            )


            # -------------------------------------------------
            # HANDLE DIFFERENT SHAP OUTPUT FORMATS
            # -------------------------------------------------

            if isinstance(shap_output, list):

                # Binary classification:
                # [class_0_values, class_1_values]

                failure_shap_values = shap_output[1][0]

            elif len(shap_output.shape) == 3:

                # Shape:
                # samples x features x classes

                failure_shap_values = shap_output[
                    0, :, 1
                ]

            else:

                # Shape:
                # samples x features

                failure_shap_values = shap_output[
                    0
                ]


            # =================================================
            # FEATURE NAMES
            # =================================================

            feature_names = (
                preprocessor
                .get_feature_names_out()
            )


            # =================================================
            # SHAP DATAFRAME
            # =================================================

            shap_df = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Value": failure_shap_values
            })


            shap_df["Absolute SHAP"] = (
                shap_df["SHAP Value"].abs()
            )


            # =================================================
            # TOP 5 FACTORS
            # =================================================

            top_factors = (
                shap_df
                .sort_values(
                    "Absolute SHAP",
                    ascending=False
                )
                .head(5)
                .copy()
            )


            # =================================================
            # CLEAN FEATURE NAMES
            # =================================================

            top_factors["Feature"] = (
                top_factors["Feature"]
                .str.replace(
                    "numerical__",
                    "",
                    regex=False
                )
                .str.replace(
                    "categorical__",
                    "",
                    regex=False
                )
            )


            # =================================================
            # SORT FOR GRAPH
            # =================================================

            plot_df = (
                top_factors
                .sort_values(
                    "SHAP Value"
                )
            )


            # =================================================
            # LARGE SHAP GRAPH
            # =================================================

            fig, ax = plt.subplots(
                figsize=(11, 5.5),
                dpi=120
            )


            bar_colors = [
                "#c94c4c"
                if value > 0
                else "#4c78a8"
                for value
                in plot_df["SHAP Value"]
            ]


            ax.barh(
                plot_df["Feature"],
                plot_df["SHAP Value"],
                color=bar_colors,
                height=0.6
            )


            ax.axvline(
                x=0,
                color="#555555",
                linewidth=1
            )


            ax.set_xlabel(
                "Impact on Failure Risk",
                fontsize=11,
                color="#17212b"
            )


            ax.set_ylabel(
                "",
                color="#17212b"
            )


            ax.set_title(
                "Top Prediction Factors",
                fontsize=14,
                fontweight="bold",
                color="#17212b",
                pad=15
            )


            ax.tick_params(
                axis="both",
                labelsize=10,
                colors="#17212b"
            )


            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#cccccc")
            ax.spines["bottom"].set_color("#cccccc")


            ax.grid(
                axis="x",
                linestyle="--",
                alpha=0.25
            )


            fig.patch.set_facecolor(
                "#ffffff"
            )

            ax.set_facecolor(
                "#ffffff"
            )


            plt.tight_layout()


            # use_container_width=True makes the graph
            # occupy the available width

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)


            st.caption(
                "Red = increases failure risk  |  "
                "Blue = reduces failure risk"
            )


# =========================================================
# OPERATING CONDITIONS
# =========================================================

if predict_button:

    st.divider()

    st.subheader("Operating Conditions")

    temperature_difference = (
        process_temperature
        -
        air_temperature
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "Rotational Speed",
            f"{rotational_speed:,.0f} rpm"
        )


    with col2:

        st.metric(
            "Torque",
            f"{torque:.1f} Nm"
        )


    with col3:

        st.metric(
            "Tool Wear",
            f"{tool_wear:.0f} min"
        )


    with col4:

        st.metric(
            "Temperature Difference",
            f"{temperature_difference:.1f} K"
        )


# =========================================================
# MODEL INFORMATION
# =========================================================

st.divider()

st.subheader("Model Information")

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Algorithm",
        "Random Forest"
    )


with col2:

    st.metric(
        "Features",
        "10"
    )


with col3:

    st.metric(
        "Threshold",
        f"{threshold * 100:.0f}%"
        if "threshold" in locals()
        else "35%"
    )


with col4:

    st.metric(
        "Explainability",
        "SHAP"
    )


# =========================================================
# SYSTEM INFORMATION
# =========================================================

st.divider()

st.subheader("System Information")

col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Application",
        "ForgeSense"
    )


with col2:

    st.metric(
        "Model Version",
        "v1.0"
    )


with col3:

    st.metric(
        "Status",
        "Operational"
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">

        <strong>ForgeSense</strong>
        • Predictive Maintenance System

        <br>

        Machine Failure Prediction
        | ML Model v1.0

    </div>
    """,
    unsafe_allow_html=True
)