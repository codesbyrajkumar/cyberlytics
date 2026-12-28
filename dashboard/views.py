
import json
import os

from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st


MODEL_LABELS = {
    "intrusion_binary": "Binary network intrusion",
    "intrusion_multiclass": "Multiclass network intrusion",
    "malware": "Malware feature classification",
    "phishing": "Phishing metadata classification",
    "network_anomaly": "Network anomaly detection",
}


def parse_payload(text):

    if len(text.encode("utf-8")) > 1_048_576:
        raise ValueError("JSON exceeds 1 MiB")

    payload = json.loads(text)

    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")

    return payload


def local_examples():

    filename = os.environ.get(
        "CYBERLYTICS_DASHBOARD_EXAMPLES"
    )

    if filename and Path(filename).is_file():

        return json.loads(
            Path(filename).read_text()
        )

    return {}


def overview(client):

    st.header("Intelligence overview")

    stats = client.get("/api/v1/intelligence/statistics")

    metrics = [
        ("Vulnerabilities", "vulnerabilities"),
        ("Known exploited", "known_exploited_vulnerabilities"),
        ("EPSS records", "epss_scores"),
        ("ATT&CK techniques", "attack_techniques"),
    ]

    for column, (label, key) in zip(
        st.columns(4),
        metrics,
    ):

        value = stats.get(key)

        column.metric(
            label,
            f"{value:,}" if value is not None else "Unavailable",
        )

    st.caption(
        "Public intelligence snapshots — not live attack telemetry."
    )

    st.subheader("Intelligence sources")

    feeds = client.get(
        "/api/v1/intelligence/feeds"
    )["feeds"]

    st.dataframe(
        pd.DataFrame(feeds),
        use_container_width=True,
        hide_index=True,
    )


def vulnerabilities(client):

    st.header("Vulnerability intelligence")

    with st.form("vulnerability_search"):

        query = st.text_input("Search CVE, product or description")

        columns = st.columns(2)

        limit = columns[0].selectbox(
            "Results per page",
            [10, 20, 50, 100],
            index=1,
        )

        page = columns[1].number_input(
            "Page",
            min_value=1,
            max_value=1000,
            value=1,
            step=1,
        )

        submitted = st.form_submit_button(
            "Search",
            type="primary",
        )

    if submitted:

        st.session_state["vulnerability_results"] = client.get(
            "/api/v1/vulnerabilities",
            params={
                "query": query,
                "limit": limit,
                "offset": (page - 1) * limit,
            },
        )

    result = st.session_state.get("vulnerability_results")

    if result is None:
        return

    records = result["records"]

    if not records:

        st.info("No matching vulnerabilities.")
        return

    frame = pd.DataFrame(records)

    visible = [
        key
        for key in (
            "cve_id",
            "cvss_score",
            "epss_score",
            "known_exploited",
            "description",
        )
        if key in frame.columns
    ]

    st.dataframe(
        frame[visible] if visible else frame,
        use_container_width=True,
        hide_index=True,
    )

    identifiers = [
        record["cve_id"]
        for record in records
        if "cve_id" in record
    ]

    if not identifiers:
        return

    cve_id = st.selectbox(
        "Select vulnerability",
        identifiers,
    )

    endpoint = (
        "/api/v1/vulnerabilities/"
        + quote(cve_id, safe="")
    )

    col1, col2 = st.columns(2)

    if col1.button("View details"):

        st.session_state["vulnerability_detail"] = {
            "cve_id": cve_id,
            "data": client.get(endpoint),
        }

    if col2.button("Assess risk", type="primary"):

        st.session_state["risk_detail"] = {
            "cve_id": cve_id,
            "data": client.get(endpoint + "/risk"),
        }

    detail = st.session_state.get("vulnerability_detail")

    if detail and detail["cve_id"] == cve_id:

        st.subheader("Vulnerability details")
        st.json(detail["data"])

    risk = st.session_state.get("risk_detail")

    if risk and risk["cve_id"] == cve_id:

        st.subheader("Risk assessment")

        explanation = risk["data"]["explanation"]

        st.metric(
            "Heuristic risk score",
            f'{explanation["risk_score"]:.2f} / 100',
        )

        st.json(risk["data"])


def detection(client):

    st.header("Detection workbench")

    available = client.get(
        "/api/v1/models"
    )["models"] + ["network_anomaly"]

    model_id = st.selectbox(
        "Detection model",
        available,
        format_func=lambda value: MODEL_LABELS.get(
            value, value
        ),
    )

    examples = local_examples()

    key = f"prediction_input_{model_id}"

    if model_id in examples:

        if st.button("Load local benchmark sample"):

            st.session_state[key] = json.dumps(
                examples[model_id],
                indent=2,
            )

    st.caption(
        "Submit authorized extracted features as JSON. "
        "Do not submit executable files, credentials or live URLs."
    )

    text = st.text_area(
        "Feature payload",
        value="{}",
        key=key,
        height=240,
    )

    if st.button("Analyze record", type="primary"):

        try:
            payload = parse_payload(text)

        except (ValueError, json.JSONDecodeError) as error:

            st.error(str(error))
            return

        endpoint = (
            "/api/v1/anomaly/predict"
            if model_id == "network_anomaly"
            else f"/api/v1/predict/{model_id}"
        )

        result = client.post(endpoint, payload)

        st.session_state["detection_result"] = {
            "model_id": model_id,
            "result": result,
        }

    saved = st.session_state.get("detection_result")

    if saved and saved["model_id"] == model_id:

        st.subheader("Analysis result")

        st.json(saved["result"])

    if model_id == "network_anomaly":

        st.warning(
            "Experimental, research-only anomaly detector. "
            "Anomaly scores are not calibrated probabilities."
        )


def correlation(client):

    st.header("Threat correlation")

    st.caption(
        "Correlate authorized historical or labeled synthetic events. "
        "This does not monitor live network traffic."
    )

    examples = local_examples()

    if "correlation" in examples:

        if st.button("Load synthetic lab events"):

            st.session_state["correlation_input"] = json.dumps(
                examples["correlation"],
                indent=2,
            )

    text = st.text_area(
        "Event batch",
        value='{"events": []}',
        key="correlation_input",
        height=260,
    )

    if st.button("Correlate events", type="primary"):

        try:

            payload = parse_payload(text)

        except ValueError as error:

            st.error(str(error))
            return

        st.session_state["correlation_result"] = client.post(
            "/api/v1/analytics/correlate",
            payload,
        )

    if "correlation_result" in st.session_state:

        st.json(st.session_state["correlation_result"])


def reports(client):

    st.header("Research reports")

    result = client.get("/api/v1/reports")

    st.dataframe(
        pd.DataFrame(result["reports"]),
        use_container_width=True,
        hide_index=True,
    )
