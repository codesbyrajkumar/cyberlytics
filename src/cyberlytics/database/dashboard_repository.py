
import json
import inspect

from pathlib import Path

import duckdb
import joblib
import networkx as nx

from cyberlytics.api.research_services import verified_path


class GraphRepository:

    def __init__(self, storage_root):

        root = Path(storage_root)

        manifest = json.loads(
            (root / "manifests/dashboard_graph.json").read_text()
        )

        path = verified_path(root, manifest)

        suffix = path.suffix.lower()

        if suffix == ".graphml":

            graph = nx.read_graphml(path)

        elif suffix == ".gexf":

            graph = nx.read_gexf(path)

        elif suffix == ".json":

            data = json.loads(path.read_text())

            if "nodes" not in data:

                if isinstance(data.get("graph"), dict):
                    data = data["graph"]

            edge_key = (
                "edges" if "edges" in data else "links"
            )

            if "nodes" not in data or edge_key not in data:
                raise ValueError("Unsupported graph JSON schema")

            parameters = inspect.signature(
                nx.node_link_graph
            ).parameters

            options = (
                {"edges": edge_key}
                if "edges" in parameters
                else {"link": edge_key}
            )

            if data["nodes"]:

                first = data["nodes"][0]

                if (
                    isinstance(first, dict)
                    and "id" not in first
                    and "node_id" in first
                ):
                    options["name"] = "node_id"

            graph = nx.node_link_graph(data, **options)

        else:

            graph = joblib.load(path)

        if not isinstance(graph, nx.Graph):
            raise ValueError("Invalid graph artifact")

        identifiers = [str(node) for node in graph.nodes]

        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Duplicate normalized graph identifiers")

        self.graph = nx.relabel_nodes(
            graph,
            {node: str(node) for node in graph.nodes},
            copy=True,
        )

    def statistics(self):

        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "directed": self.graph.is_directed(),
        }

    def describe(self, node):

        data = self.graph.nodes[node]

        return {
            "id": str(node),
            "label": str(
                data.get("label", data.get("name", node))
            ),
            "type": str(
                data.get("node_type", data.get("type", "unknown"))
            ),
        }

    def search(self, query="", limit=20):

        if not 1 <= limit <= 50:
            raise ValueError("Invalid limit")

        query = query.casefold().strip()

        records = []

        for node in self.graph.nodes:

            item = self.describe(node)

            text = (
                item["id"] + " " + item["label"]
            ).casefold()

            if query in text:

                records.append(item)

                if len(records) >= limit:
                    break

        return records

    def neighborhood(self, node_id, limit=40):

        if node_id not in self.graph:
            raise KeyError("Unknown graph node")

        if not 1 <= limit <= 50:
            raise ValueError("Invalid limit")

        neighbors = set(self.graph.neighbors(node_id))

        if self.graph.is_directed():

            neighbors.update(
                self.graph.predecessors(node_id)
            )

        neighbors.discard(node_id)

        selected = [node_id] + sorted(neighbors)[:limit]

        subgraph = self.graph.subgraph(selected)

        edges = []

        for source, target, data in subgraph.edges(data=True):

            if len(edges) >= 200:
                break

            edges.append({
                "source": str(source),
                "target": str(target),
                "relation": str(
                    data.get(
                        "relationship",
                        data.get("relation", data.get("type", "")),
                    )
                ),
            })

        return {
            "center": node_id,
            "nodes": [
                self.describe(node)
                for node in selected
            ],
            "edges": edges,
            "truncated": (
                len(neighbors) > limit
                or subgraph.number_of_edges() > 200
            ),
        }


class DashboardRepository:

    def __init__(self, storage_root):

        self.root = Path(storage_root)

    def mitre_search(self, query="", limit=30, offset=0):

        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Invalid pagination")

        database = (
            self.root
            / "data/processed/intelligence/intelligence.duckdb"
        )

        with duckdb.connect(
            str(database),
            read_only=True,
        ) as connection:

            columns = [
                row[0]
                for row in connection.execute(
                    "DESCRIBE attack_techniques"
                ).fetchall()
            ]

            searchable = [
                column for column in (
                    "technique_id",
                    "attack_id",
                    "external_id",
                    "id",
                    "name",
                    "description",
                    "tactics",
                )
                if column in columns
            ]

            sql = "SELECT * FROM attack_techniques"

            parameters = []

            if query.strip():

                if not searchable:
                    raise ValueError("No searchable technique columns")

                sql += " WHERE " + " OR ".join(
                    f'contains(lower(CAST("{column}" AS VARCHAR)), lower(?))'
                    for column in searchable
                )

                parameters = [query] * len(searchable)

            sql += " LIMIT ? OFFSET ?"

            parameters.extend([limit, offset])

            cursor = connection.execute(sql, parameters)

            names = [
                column[0] for column in cursor.description
            ]

            records = [
                dict(zip(names, row))
                for row in cursor.fetchall()
            ]

        return {
            "records": records,
            "count": len(records),
        }

    def performance(self):

        pointer = json.loads(
            (
                self.root
                / "restore_points/phase09_latest.json"
            ).read_text()
        )

        relative = "manifests/models/registry.json"

        artifact = next(
            item for item in pointer["restore_files"]
            if item["relative_path"] == relative
        )

        registry = json.loads(
            verified_path(self.root, artifact).read_text()
        )

        results = []

        for model in registry["models"]:

            results.append({
                "model_id": model["model_id"],
                "model_name": model["model_name"],
                "dataset_id": model["dataset_id"],
                "test_metrics": model.get("test_metrics"),
                "license_verified": model.get("license_verified"),
                "commercial_use": model.get("commercial_use"),
            })

        return results

