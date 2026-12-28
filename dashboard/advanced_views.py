
import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def mitre_explorer(client):

    st.header("MITRE ATT&CK explorer")

    with st.form("mitre_search"):

        query = st.text_input("Search ATT&CK techniques")

        limit = st.selectbox(
            "Maximum results",
            [10, 30, 50, 100],
            index=1,
        )

        submitted = st.form_submit_button(
            "Search",
            type="primary",
        )

    if submitted:

        st.session_state["mitre_results"] = client.get(
            "/api/v1/mitre/techniques",
            params={"query": query, "limit": limit},
        )

    result = st.session_state.get("mitre_results")

    if result is not None:

        st.dataframe(
            pd.DataFrame(result["records"]),
            use_container_width=True,
            hide_index=True,
        )


def knowledge_graph(client):

    st.header("Threat intelligence knowledge graph")

    stats = client.get("/api/v1/graph/summary")

    cols = st.columns(2)

    cols[0].metric("Nodes", f'{stats["nodes"]:,}')
    cols[1].metric("Relationships", f'{stats["edges"]:,}')

    with st.form("graph_search"):

        query = st.text_input(
            "Search node identifier or label"
        )

        submitted = st.form_submit_button("Find nodes")

    if submitted:

        st.session_state["graph_search_results"] = client.get(
            "/api/v1/graph/search",
            params={"query": query, "limit": 30},
        )["nodes"]

    records = st.session_state.get(
        "graph_search_results", []
    )

    if not records:
        return

    labels = {
        item["id"]: item["label"]
        for item in records
    }

    selected = st.selectbox(
        "Select node",
        list(labels),
        format_func=lambda value: labels[value],
    )

    if st.button("Visualize neighborhood", type="primary"):

        st.session_state["graph_neighborhood"] = client.get(
            "/api/v1/graph/neighborhood",
            params={
                "node_id": selected,
                "limit": 40,
            },
        )

    result = st.session_state.get("graph_neighborhood")

    if result is None or result["center"] != selected:
        return

    graph = nx.Graph()

    graph.add_nodes_from(
        item["id"] for item in result["nodes"]
    )

    graph.add_edges_from(
        (edge["source"], edge["target"])
        for edge in result["edges"]
    )

    positions = nx.spring_layout(graph, seed=42)

    edge_x, edge_y = [], []

    for source, target in graph.edges:

        edge_x.extend([
            positions[source][0],
            positions[target][0],
            None,
        ])

        edge_y.extend([
            positions[source][1],
            positions[target][1],
            None,
        ])

    figure = go.Figure()

    figure.add_scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line={"width": 1, "color": "#526779"},
        hoverinfo="none",
        showlegend=False,
    )

    nodes = result["nodes"]

    figure.add_scatter(
        x=[positions[item["id"]][0] for item in nodes],
        y=[positions[item["id"]][1] for item in nodes],
        mode="markers",
        text=[
            item["label"] + " | " + item["type"]
            for item in nodes
        ],
        marker={
            "size": [
                20 if item["id"] == result["center"] else 11
                for item in nodes
            ],
            "color": [
                "#39C5B3"
                if item["id"] == result["center"]
                else "#7EA9FD"
                for item in nodes
            ],
        },
        showlegend=False,
    )

    figure.update_layout(
        template="plotly_dark",
        height=550,
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 0, "r": 0, "t": 10, "b": 10},
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    if result["truncated"]:

        st.caption(
            "Neighborhood limited to keep visualization responsive."
        )

    st.caption(
        "Visual links show connectivity. "
        "The table preserves source and target direction."
    )

    st.dataframe(
        pd.DataFrame(result["edges"]),
        hide_index=True,
        use_container_width=True,
    )


def heldout_performance(client):

    st.header("Held-out model performance")

    models = client.get("/api/v1/models/performance")

    rows = []

    for model in models:

        metrics = model["test_metrics"] or {}

        rows.append({
            "model": model["model_id"],
            "algorithm": model["model_name"],
            "accuracy": metrics.get("accuracy"),
            "balanced_accuracy": metrics.get("balanced_accuracy"),
            "f1_macro": metrics.get("f1_macro"),
            "roc_auc": metrics.get(
                "roc_auc",
                metrics.get("roc_auc_macro_ovr"),
            ),
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )

    if not models:
        return

    selected = st.selectbox(
        "Model details",
        [model["model_id"] for model in models],
    )

    model = next(
        item for item in models
        if item["model_id"] == selected
    )

    metrics = model["test_metrics"] or {}

    matrix = metrics.get("confusion_matrix")

    if matrix is not None:

        labels = [
            str(label)
            for label in metrics.get(
                "labels",
                range(len(matrix)),
            )
        ]

        figure = go.Figure(
            go.Heatmap(
                z=matrix,
                x=labels,
                y=labels,
                colorscale="Teal",
                text=matrix,
                texttemplate="%{text}",
            )
        )

        figure.update_layout(
            template="plotly_dark",
            title="Held-out test confusion matrix",
            xaxis_title="Predicted label",
            yaxis_title="Actual label",
            height=450,
        )

        figure.update_yaxes(autorange="reversed")

        st.plotly_chart(
            figure,
            use_container_width=True,
        )

    with st.expander("Complete registered test metrics"):

        st.json(metrics)

    if not model.get("license_verified"):

        st.warning("Dataset licensing has not been fully verified.")
