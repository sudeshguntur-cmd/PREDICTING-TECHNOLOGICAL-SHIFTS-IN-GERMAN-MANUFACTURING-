
import os

import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


API_URL = os.getenv(
    "MANUFACTURING_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


st.set_page_config(
    page_title="German Manufacturing Intelligence",
    page_icon="🏭",
    layout="wide"
)


# ============================================
# FRONTEND TO BACKEND COMMUNICATION
# ============================================

def api_get(endpoint):

    try:

        response = requests.get(
            f"{API_URL}{endpoint}",
            timeout=30
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"API connection error: {error}")

        return None


def api_post(endpoint, payload):

    try:

        response = requests.post(
            f"{API_URL}{endpoint}",
            json=payload,
            timeout=60
        )

        response.raise_for_status()

        return response.json()

    except requests.HTTPError as error:

        st.error(
            f"Prediction request failed: {error}"
        )

        st.write(response.text)

        return None

    except requests.RequestException as error:

        st.error(f"API connection error: {error}")

        return None


# ============================================
# SIDEBAR
# ============================================

st.sidebar.title(
    "Manufacturing Intelligence"
)

st.sidebar.caption(
    "AI | Industrial IoT | Green Technologies"
)

health = api_get("/health")

if health is None:

    st.warning(
        "Start the FastAPI backend before "
        "running this application."
    )

    st.code(
        "python -m uvicorn backend.main:app --reload"
    )

    st.stop()


st.sidebar.success("Backend API connected")

info = api_get("/model-info")

if info is None:

    st.stop()


indicators = info["indicators"]

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",

        "Technology and Sustainability",

        "Technology Forecasting",

        "Industrial Anomaly Prediction",

        "Model Evaluation"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Germany-focused academic research prototype"
)


# ============================================
# PAGE 1: PROJECT OVERVIEW
# ============================================

if page == "Project Overview":

    st.title(
        "German Manufacturing Intelligence"
    )

    st.subheader(
        "AI-driven strategic forecasting and "
        "industrial condition monitoring"
    )

    st.write(
        "The system combines national technology-readiness "
        "forecasting with machine-level anomaly detection "
        "to support manufacturing decisions."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Datasets",
        2
    )

    c2.metric(
        "WDI Observations",
        info.get("wdi_observations")
    )

    c3.metric(
        "Germany Observations",
        info.get("germany_observations")
    )

    c4.metric(
        "Industrial Sensor Readings",
        info["genesis_observations"]
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader(
            "Strategic Analytics"
        )

        st.write(
            "Digital readiness, renewable energy, "
            "economic trends and projections to 2030."
        )

    with right:

        st.subheader(
            "Operational Analytics"
        )

        st.write(
            "Machine condition classification, "
            "sensor monitoring and anomaly detection."
        )

    st.subheader("System Architecture")

    st.graphviz_chart("""
        digraph {
            rankdir=LR;
            Notebook -> Joblib;
            Joblib -> FastAPI;
            Streamlit -> FastAPI [label="Request"];
            FastAPI -> Streamlit [label="Prediction"];
        }
    """)

    st.info(
        "National indicators measure technology readiness "
        "rather than direct manufacturing AI or IoT adoption."
    )


# ============================================
# PAGE 2: TECHNOLOGY AND SUSTAINABILITY
# ============================================

elif page == "Technology and Sustainability":

    st.title(
        "Technology and Sustainability Trends"
    )

    indicator = st.selectbox(
        "Select indicator",

        list(indicators),

        format_func=lambda x: indicators[x]
    )

    data = api_get(
        f"/historical-data/{indicator}"
    )

    if data:

        df = pd.DataFrame(data)

        year_range = st.slider(
            "Historical period",
            min_value=int(df["year"].min()),
            max_value=int(df["year"].max()),
            value=(
                int(df["year"].min()),
                int(df["year"].max())
            )
        )

        df = df[
            df["year"].between(*year_range)
        ]

        fig = px.line(
            df,
            x="year",
            y=indicator,
            markers=True,
            title=indicators[indicator]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            df,
            use_container_width=True
        )


    st.subheader(
        "International Benchmarking"
    )

    benchmark_data = api_get(
        f"/benchmark/{indicator}"
    )

    if benchmark_data:

        benchmark = pd.DataFrame(
            benchmark_data
        )

        countries = sorted(
            benchmark["country_name"]
            .dropna().unique()
        )

        selected = st.multiselect(
            "Select industrial economies",
            countries,
            default=countries[:5]
        )

        filtered = benchmark[
            benchmark["country_name"].isin(
                selected
            )
        ]

        if not filtered.empty:

            fig = px.line(
                filtered,
                x="year",
                y=indicator,
                color="country_name",
                markers=True
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ============================================
# PAGE 3: TECHNOLOGY FORECASTING
# ============================================

elif page == "Technology Forecasting":

    st.title(
        "Machine Learning Technology Forecasting"
    )

    indicator = st.selectbox(
        "Select forecasting indicator",

        list(indicators),

        format_func=lambda x: indicators[x]
    )

    end_year = st.slider(
        "Projection endpoint",
        min_value=2024,
        max_value=2030,
        value=2030
    )

    if st.button(
        "Generate Forecast",
        type="primary"
    ):

        payload = {
            "indicator": indicator,
            "end_year": end_year
        }

        with st.spinner(
            "Requesting prediction from backend..."
        ):

            result = api_post(
                "/forecast",
                payload
            )

        if result:

            st.success(
                "Model prediction received successfully"
            )

            forecasts = pd.DataFrame(
                result["forecasts"]
            )

            historical = api_get(
                f"/historical-data/{indicator}"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Selected Model",
                result["model"]
            )

            c2.metric(
                "Last Observed Value",
                f"{result['last_observed_value']:.2f}"
            )

            c3.metric(
                f"{end_year} Projection",
                f"{forecasts['Forecast'].iloc[-1]:.2f}"
            )

            fig = go.Figure()

            if historical:

                hist = pd.DataFrame(
                    historical
                )

                fig.add_trace(
                    go.Scatter(
                        x=hist["year"],
                        y=hist[indicator],
                        mode="lines+markers",
                        name="Historical observations"
                    )
                )

            fig.add_trace(
                go.Scatter(
                    x=forecasts["Year"],
                    y=forecasts["Forecast"],
                    mode="lines+markers",
                    name="Model projection",
                    line=dict(dash="dash")
                )
            )

            fig.add_vline(
                x=2023,
                line_dash="dot"
            )

            fig.update_layout(
                title=result["indicator_name"],
                xaxis_title="Year",
                yaxis_title=result["indicator_name"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                forecasts,
                use_container_width=True
            )

            with st.expander(
                "View backend API communication"
            ):

                st.write("POST /forecast")

                st.write("Request:")

                st.json(payload)

                st.write("Response:")

                st.json(result)

    st.info(
        "Projections originate from the 2023 dataset "
        "endpoint and should be interpreted cautiously."
    )


# ============================================
# PAGE 4: INDUSTRIAL ANOMALY PREDICTION
# ============================================

elif page == "Industrial Anomaly Prediction":

    st.title(
        "Industrial Machine Condition Prediction"
    )

    st.write(
        "Enter industrial sensor measurements and "
        "request predictions from the trained "
        "machine learning model."
    )

    features = info[
        "classifier_features"
    ]

    sample_index = st.number_input(
        "Select recorded sensor sample",

        min_value=0,

        max_value=(
            info["genesis_observations"] - 1
        ),

        value=0,

        step=1
    )

    sample = api_get(
        f"/sensor-sample/{int(sample_index)}"
    )

    if sample:

        st.caption(
            "You can edit the recorded sensor values "
            "before requesting a prediction."
        )

        inputs = {}

        with st.form(
            key=f"prediction_form_{sample_index}"
        ):

            columns = st.columns(3)

            for i, feature in enumerate(features):

                with columns[i % 3]:

                    inputs[feature] = st.number_input(
                        feature,

                        value=float(
                            sample["features"][feature]
                        ),

                        format="%.6f",

                        key=f"{sample_index}_{feature}"
                    )

            submitted = st.form_submit_button(
                "Predict Machine Condition",
                type="primary"
            )


        if submitted:

            payload = {
                "features": inputs
            }

            result = api_post(
                "/predict-anomaly",
                payload
            )

            if result:

                condition = result[
                    "predicted_condition"
                ]

                if result["predicted_label"] == 0:

                    st.success(
                        f"Prediction: {condition}"
                    )

                else:

                    st.warning(
                        f"Prediction: {condition}"
                    )

                st.metric(
                    "Classification Model",
                    result["model"]
                )

                unchanged = all(
                    inputs[key] ==
                    sample["features"][key]

                    for key in features
                )

                if unchanged:

                    st.write(
                        "Recorded annotation:",
                        sample["actual_condition"]
                    )

                probability_df = pd.DataFrame({
                    "Condition": list(
                        result["probabilities"].keys()
                    ),

                    "Probability": list(
                        result["probabilities"].values()
                    )
                })

                fig = px.bar(
                    probability_df,
                    x="Condition",
                    y="Probability",
                    color="Condition",
                    range_y=[0, 1],
                    title="Model Class Probabilities"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                with st.expander(
                    "View backend API communication"
                ):

                    st.write(
                        "POST /predict-anomaly"
                    )

                    st.write("Request:")

                    st.json(payload)

                    st.write("Response:")

                    st.json(result)

    st.caption(
        "Recorded samples may belong to training or "
        "evaluation partitions. Model probabilities are "
        "not calibrated industrial failure risks."
    )

    st.warning(
        "This experimental system does not replace "
        "industrial safety procedures or qualified "
        "maintenance inspections."
    )


# ============================================
# PAGE 5: MODEL EVALUATION
# ============================================

elif page == "Model Evaluation":

    st.title(
        "Model Performance and Explainability"
    )

    metrics = api_get("/metrics")

    if metrics:

        tab1, tab2, tab3, tab4 = st.tabs([
            "Forecasting",

            "Classification",

            "Isolation Forest",

            "Feature Importance"
        ])

        with tab1:

            if "forecasting" in metrics:

                df = pd.DataFrame(
                    metrics["forecasting"]
                )

                st.dataframe(
                    df,
                    use_container_width=True
                )

                target = st.selectbox(
                    "Evaluation indicator",
                    df["Target"].unique()
                )

                filtered = df[
                    df["Target"] == target
                ]

                fig = px.bar(
                    filtered,
                    x="Model",
                    y="MAE",
                    color="Model",
                    title="Forecasting Test MAE"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )


        with tab2:

            if "classification" in metrics:

                df = pd.DataFrame(
                    metrics["classification"]
                )

                st.dataframe(
                    df,
                    use_container_width=True
                )

                comparison = df.melt(
                    id_vars=["Model"],
                    value_vars=[
                        "Accuracy",
                        "Balanced Accuracy",
                        "Macro F1",
                        "Anomaly Recall"
                    ],
                    var_name="Metric",
                    value_name="Score"
                )

                fig = px.bar(
                    comparison,
                    x="Model",
                    y="Score",
                    color="Metric",
                    barmode="group",
                    range_y=[0, 1]
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Stratified holdout results may be "
                    "affected by temporal dependence."
                )


        with tab3:

            if "isolation_forest" in metrics:

                df = pd.DataFrame(
                    metrics["isolation_forest"]
                )

                st.dataframe(
                    df,
                    use_container_width=True
                )

                fig = px.bar(
                    df,
                    x="Run",
                    y="Flagged Percentage",
                    color="Run"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Flagged percentages are not "
                    "verified detection accuracy."
                )

            if "chronological_isolation" in metrics:

                st.subheader(
                    "Chronological Evaluation"
                )

                st.dataframe(
                    pd.DataFrame(
                        metrics["chronological_isolation"]
                    ),
                    use_container_width=True
                )


        with tab4:

            if "feature_importance" in metrics:

                df = pd.DataFrame(
                    metrics["feature_importance"]
                )

                fig = px.bar(
                    df.head(10),
                    x="Importance",
                    y="Feature",
                    orientation="h"
                )

                fig.update_layout(
                    yaxis=dict(
                        autorange="reversed"
                    )
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )
