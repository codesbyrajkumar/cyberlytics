
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ACCENT = "#39C5B3"


def explanation(client):

    st.header("Explainable AI")

    model_id = st.selectbox(
        "Select trained model",
        client.get("/api/v1/models")["models"],
    )

    report = client.get(
        f"/api/v1/explanations/{model_id}"
    )

    calibration = report["calibration"]

    st.caption(
        f'{report["model_name"]} — representative validation samples'
    )

    columns = st.columns(3)

    columns[0].metric(
        "Calibration error",
        f'{calibration["expected_calibration_error"]:.4f}',
    )

    columns[1].metric(
        "Brier score",
        f'{calibration["brier_score"]:.4f}',
    )

    columns[2].metric(
        "Log loss",
        f'{calibration["log_loss"]:.4f}',
    )

    curve = calibration["reliability_curve"]

    figure = go.Figure()

    figure.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Perfect calibration",
        line={"dash": "dash", "color": "#8995A5"},
    )

    figure.add_scatter(
        x=[item["mean_confidence"] for item in curve],
        y=[item["observed_frequency"] for item in curve],
        mode="lines+markers",
        name="Observed",
        line={"color": ACCENT},
    )

    figure.update_layout(
        template="plotly_dark",
        title="Probability reliability",
        xaxis_title="Mean predicted probability",
        yaxis_title="Observed frequency",
        height=360,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    importance = pd.DataFrame(
        report["permutation"]["importance"]
    ).head(15)

    if not importance.empty:

        figure = px.bar(
            importance.sort_values("importance_mean"),
            x="importance_mean",
            y="feature_group",
            orientation="h",
            template="plotly_dark",
            title="Grouped permutation importance",
            color_discrete_sequence=[ACCENT],
        )

        figure.update_layout(
            xaxis_title="Validation macro-F1 decrease",
            yaxis_title=None,
            height=420,
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
        )

    shap_report = report["shap"]

    if shap_report["available"]:

        st.subheader("SHAP contributions")

        frame = pd.DataFrame(
            shap_report["global_importance"]
        )

        figure = px.bar(
            frame.sort_values("absolute_contribution"),
            x="absolute_contribution",
            y="feature",
            orientation="h",
            template="plotly_dark",
            color_discrete_sequence=["#7EA9FD"],
        )

        figure.update_layout(
            yaxis_title=None,
            height=420,
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
        )

        with st.expander("Representative sample explanations"):

            st.json(shap_report["local_importance"])

    else:

        st.info("SHAP is unavailable for this selected model.")

    st.caption(
        "Feature importance describes model behaviour, not causality."
    )


def model_performance(client):

    st.header("Model diagnostics")

    records = []

    for model_id in client.get("/api/v1/models")["models"]:

        report = client.get(
            f"/api/v1/explanations/{model_id}"
        )

        calibration = report["calibration"]

        records.append({
            "model": model_id,
            "selected_algorithm": report["model_name"],
            "evaluation_partition": report["partition"],
            "calibration_error":
                calibration["expected_calibration_error"],
            "brier_score": calibration["brier_score"],
            "log_loss": calibration["log_loss"],
            "SHAP": report["shap"]["available"],
        })

    st.dataframe(
        pd.DataFrame(records),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "These are validation calibration diagnostics, "
        "not new held-out test results."
    )


def assistant(client):

    st.header("Intelligence assistant")

    st.caption(
        "Offline retrieval-based answers from the saved "
        "Cyberlytics intelligence corpus."
    )

    history = st.session_state.setdefault(
        "assistant_history",
        [],
    )

    def render_answer(result):

        if isinstance(result, dict):

            answer = result.get("answer")

            if isinstance(answer, str):
                st.text(answer)
            else:
                st.json(result)

            if "citations" in result:

                with st.expander("Supporting evidence"):
                    st.json(result["citations"])

        else:
            st.json(result)

    for entry in history:

        with st.chat_message("user"):
            st.text(entry["question"])

        with st.chat_message("assistant"):
            render_answer(entry["response"])

    question = st.chat_input(
        "Ask about defensive cybersecurity intelligence"
    )

    if question:

        if len(question) > 512:

            st.error("Question must not exceed 512 characters")
            return

        with st.chat_message("user"):
            st.text(question)

        with st.chat_message("assistant"):

            with st.spinner("Retrieving intelligence..."):

                result = client.post(
                    "/api/v1/assistant",
                    {
                        "question": question,
                        "top_k": 5,
                    },
                )

            render_answer(result)

        history.append({
            "question": question,
            "response": result,
        })

        st.session_state["assistant_history"] = history[-20:]


def semantic_search(client):

    st.header("Semantic intelligence search")

    with st.form("semantic_search"):

        query = st.text_input("Intelligence query")
        top_k = st.slider("Maximum results", 1, 10, 5)

        submitted = st.form_submit_button(
            "Search",
            type="primary",
        )

    if submitted and query.strip():

        st.session_state["semantic_results"] = client.post(
            "/api/v1/intelligence/search",
            {
                "query": query,
                "top_k": top_k,
            },
        )

    if "semantic_results" in st.session_state:

        st.json(st.session_state["semantic_results"])
