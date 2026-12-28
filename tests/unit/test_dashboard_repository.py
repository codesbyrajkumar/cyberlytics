
import json
import hashlib

import duckdb
import pytest

from cyberlytics.database.dashboard_repository import (
    GraphRepository,
    DashboardRepository,
)


@pytest.fixture
def graph_repository(tmp_path):

    graph = {
        "directed": True,
        "multigraph": False,
        "graph": {},
        "nodes": [
            {"id": "synthetic-a", "label": "Example A"},
            {"id": "synthetic-b", "label": "Example B"},
            {"id": "synthetic-c", "label": "Example C"},
        ],
        "edges": [
            {"source": "synthetic-a", "target": "synthetic-b"},
            {"source": "synthetic-a", "target": "synthetic-c"},
        ],
    }

    path = tmp_path / "graph.json"

    path.write_text(json.dumps(graph))

    manifest_root = tmp_path / "manifests"
    manifest_root.mkdir()

    manifest = {
        "relative_path": "graph.json",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }

    (manifest_root / "dashboard_graph.json").write_text(
        json.dumps(manifest)
    )

    return GraphRepository(tmp_path)


def test_graph_statistics(graph_repository):

    assert graph_repository.statistics()["nodes"] == 3
    assert graph_repository.statistics()["edges"] == 2


def test_graph_search(graph_repository):

    assert len(graph_repository.search("Example A")) == 1


def test_graph_neighborhood_limit(graph_repository):

    result = graph_repository.neighborhood(
        "synthetic-a",
        limit=1,
    )

    assert len(result["nodes"]) == 2
    assert result["truncated"]


def test_unknown_graph_node(graph_repository):

    with pytest.raises(KeyError):

        graph_repository.neighborhood("unknown")


def test_mitre_search(tmp_path):

    root = tmp_path / "data/processed/intelligence"
    root.mkdir(parents=True)

    with duckdb.connect(
        str(root / "intelligence.duckdb")
    ) as connection:

        connection.execute("""
            CREATE TABLE attack_techniques (
                technique_id VARCHAR,
                name VARCHAR
            )
        """)

        connection.execute(
            "INSERT INTO attack_techniques VALUES (?, ?)",
            ["synthetic-technique", "Synthetic example"],
        )

    repository = DashboardRepository(tmp_path)

    assert repository.mitre_search("example")["count"] == 1


def test_mitre_parameterization(tmp_path):

    root = tmp_path / "data/processed/intelligence"
    root.mkdir(parents=True)

    with duckdb.connect(
        str(root / "intelligence.duckdb")
    ) as connection:

        connection.execute("""
            CREATE TABLE attack_techniques (
                technique_id VARCHAR,
                name VARCHAR
            )
        """)

        connection.execute(
            "INSERT INTO attack_techniques VALUES (?, ?)",
            ["test", "Synthetic example"],
        )

    repository = DashboardRepository(tmp_path)

    assert repository.mitre_search("' OR 1=1 --")["count"] == 0
