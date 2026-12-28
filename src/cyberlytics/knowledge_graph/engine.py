
import networkx as nx


class ThreatKnowledgeGraph:

    def __init__(self):

        self.graph = nx.MultiDiGraph()

    def add_entity(self, identifier, entity_type, **attributes):

        identifier = str(identifier).strip()

        if not identifier:
            raise ValueError("Empty entity identifier")

        node = f"{entity_type}:{identifier}"

        self.graph.add_node(
            node,
            entity_type=entity_type,
            identifier=identifier,
            **attributes,
        )

        return node

    def add_relation(self, source, target, relation):

        if source not in self.graph:
            raise ValueError("Unknown source entity")

        if target not in self.graph:
            raise ValueError("Unknown target entity")

        self.graph.add_edge(
            source,
            target,
            key=relation,
            relation=relation,
        )

    def add_vulnerability(self, record):

        node = self.add_entity(
            record["cve_id"],
            "vulnerability",
        )

        if record.get("vendor"):

            vendor = self.add_entity(
                record["vendor"],
                "vendor",
            )

            self.add_relation(
                node,
                vendor,
                "affects_vendor",
            )

            if record.get("product"):

                product = self.add_entity(
                    f"{record['vendor']}/{record['product']}",
                    "product",
                )

                self.add_relation(
                    node,
                    product,
                    "affects_product",
                )

                self.add_relation(
                    product,
                    vendor,
                    "associated_vendor",
                )

        for weakness in record.get("weaknesses") or []:

            if not str(weakness).startswith("CWE-"):
                continue

            weakness_node = self.add_entity(
                weakness,
                "weakness",
            )

            self.add_relation(
                node,
                weakness_node,
                "has_weakness",
            )

        if record.get("known_exploited") is True:

            catalog = self.add_entity(
                "CISA-KEV",
                "catalog",
            )

            self.add_relation(
                node,
                catalog,
                "listed_in",
            )

        return node

    def add_technique(self, record):

        node = self.add_entity(
            record["technique_id"],
            "technique",
            name=record.get("name", ""),
        )

        for tactic in record.get("tactics") or []:

            tactic_node = self.add_entity(
                tactic,
                "tactic",
            )

            self.add_relation(
                node,
                tactic_node,
                "associated_tactic",
            )

        for platform in record.get("platforms") or []:

            platform_node = self.add_entity(
                platform,
                "platform",
            )

            self.add_relation(
                node,
                platform_node,
                "associated_platform",
            )

        return node

    def neighbors(self, node, limit=50):

        if node not in self.graph:
            return []

        if not 1 <= limit <= 1000:
            raise ValueError("Invalid neighbor limit")

        neighbors = (
            set(self.graph.successors(node))
            | set(self.graph.predecessors(node))
        )

        return [
            {
                "node": neighbor,
                **self.graph.nodes[neighbor],
            }
            for neighbor in sorted(neighbors)[:limit]
        ]

    def statistics(self):

        node_types = {}
        relation_types = {}

        for _, attributes in self.graph.nodes(data=True):

            kind = attributes["entity_type"]

            node_types[kind] = node_types.get(kind, 0) + 1

        for _, _, attributes in self.graph.edges(data=True):

            kind = attributes["relation"]

            relation_types[kind] = (
                relation_types.get(kind, 0) + 1
            )

        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "node_types": node_types,
            "relation_types": relation_types,
            "weakly_connected_components": (
                nx.number_weakly_connected_components(
                    self.graph
                )
            ),
        }

    def export(self):

        return nx.node_link_data(
            self.graph,
            edges="edges",
        )

    @classmethod
    def restore(cls, document):

        instance = cls()

        instance.graph = nx.node_link_graph(
            document,
            edges="edges",
        )

        return instance
