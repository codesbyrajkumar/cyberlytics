
import os

import streamlit as st

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

for directory in [PROJECT_ROOT, PROJECT_ROOT / "src"]:
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from dashboard.client import APIClient, APIError

from dashboard.views import (
    overview,
    vulnerabilities,
    detection,
    correlation,
    reports,
)

from dashboard.research_views import (
    explanation,
    model_performance,
    assistant,
    semantic_search,
)


from dashboard.advanced_views import (
    mitre_explorer,
    knowledge_graph,
    heldout_performance,
)

st.set_page_config(
    page_title="Cyberlytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
[data-testid="stMetric"] {
    background: #142132;
    border: 1px solid #26374B;
    border-radius: 10px;
    padding: 16px;
}
[data-testid="stMetricValue"] {
    color: #39C5B3;
}
</style>
""", unsafe_allow_html=True)

base_url = os.environ.get(
    "CYBERLYTICS_API_URL",
    "http://127.0.0.1:8000",
)

if not st.session_state.get("token"):

    st.title("Cyberlytics")

    st.caption(
        "AI-powered cyber threat intelligence platform"
    )

    left, center, right = st.columns([1, 2, 1])

    with center:

        with st.form("login", clear_on_submit=True):

            username = st.text_input("Username")

            password = st.text_input(
                "Password",
                type="password",
            )

            submitted = st.form_submit_button(
                "Sign in",
                type="primary",
            )

        if submitted:

            try:

                client = APIClient(base_url)

                token = client.login(username, password)

                st.session_state["token"] = token

                st.rerun()

            except APIError as error:

                st.error(str(error))

    st.stop()

client = APIClient(
    base_url,
    token=st.session_state["token"],
)

with st.sidebar:

    st.title("CYBERLYTICS")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Vulnerability intelligence",
            "Detection workbench",
            "Threat correlation",
            "Semantic search",
            "AI assistant",
            "Explainable AI",
            "Model diagnostics",
            "Research reports",
            "MITRE ATT&CK",
            "Knowledge graph",
            "Held-out model performance",
            "Settings",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    if st.button("Sign out"):

        st.session_state.clear()

        st.rerun()

pages = {
    "Overview": overview,
    "Vulnerability intelligence": vulnerabilities,
    "Detection workbench": detection,
    "Threat correlation": correlation,
    "Semantic search": semantic_search,
    "AI assistant": assistant,
    "Explainable AI": explanation,
    "Model diagnostics": model_performance,
    "Research reports": reports,
    "MITRE ATT&CK": mitre_explorer,
    "Knowledge graph": knowledge_graph,
    "Held-out model performance": heldout_performance,
}

try:

    if page == "Settings":

        st.header("Settings")

        st.subheader("Session")
        st.json(client.get("/api/v1/auth/me"))

        st.subheader("Backend")
        st.json(client.get("/health"))

    else:

        pages[page](client)

except APIError as error:

    if error.status == 401:

        st.session_state.clear()

        st.rerun()

    else:

        st.error(str(error))

