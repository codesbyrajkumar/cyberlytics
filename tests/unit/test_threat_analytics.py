
import pytest

from cyberlytics.risk.engine import (
    VulnerabilityRiskEngine,
)

from cyberlytics.correlation.engine import (
    ThreatCorrelationEngine,
)

from cyberlytics.knowledge_graph.engine import (
    ThreatKnowledgeGraph,
)


@pytest.fixture
def risk():

    return VulnerabilityRiskEngine()


@pytest.fixture
def correlation():

    return ThreatCorrelationEngine()


@pytest.fixture
def graph():

    return ThreatKnowledgeGraph()


def event(
    identifier="e1",
    asset="asset1",
    source="intrusion_binary",
    score=0.9,
    timestamp="2026-01-01T12:00:00+00:00",
):

    return {
        "event_id": identifier,
        "asset_id": asset,
        "source": source,
        "score": score,
        "timestamp": timestamp,
    }


def test_maximum_risk(risk):

    result = risk.calculate(10, 1, True, 1)

    assert result["risk_score"] == 100
    assert result["risk_level"] == "CRITICAL"


def test_minimum_risk(risk):

    assert risk.calculate(
        0, 0, False, 0
    )["risk_score"] == 0


def test_missing_risk_inputs(risk):

    result = risk.calculate()

    assert result["evidence_coverage"] == 0
    assert result["risk_upper_bound"] == 100
    assert result["requires_review"]


def test_missing_asset(risk):

    result = risk.calculate(10, 1, True)

    assert result["risk_score"] == 90
    assert result["evidence_coverage"] == 0.9


def test_invalid_cvss(risk):

    with pytest.raises(ValueError):
        risk.calculate(cvss_score=11)


def test_invalid_epss(risk):

    with pytest.raises(ValueError):
        risk.calculate(epss_score=-1)


def test_invalid_asset(risk):

    with pytest.raises(ValueError):
        risk.calculate(asset_criticality=2)


def test_nonfinite_risk(risk):

    with pytest.raises(ValueError):
        risk.calculate(cvss_score=float("inf"))


def test_nan_risk(risk):

    result = risk.calculate(
        cvss_score=float("nan")
    )

    assert "cvss" in result["missing_components"]


def test_kev_priority(risk):

    assert risk.calculate(
        known_exploited=True
    )["risk_level"] == "HIGH"


def test_risk_ranking(risk):

    records = [
        {
            "cve_id": "CVE-2025-1000",
            "cvss_score": 2,
            "epss_score": 0.1,
            "known_exploited": False,
        },
        {
            "cve_id": "CVE-2025-1001",
            "cvss_score": 10,
            "epss_score": 0.9,
            "known_exploited": True,
        },
    ]

    assert risk.rank(records)[0][
        "cve_id"
    ] == "CVE-2025-1001"


def test_risk_not_probability(risk):

    assert not risk.calculate()[
        "calibrated_probability"
    ]


def test_empty_correlation(correlation):

    assert correlation.correlate([]) == []


def test_single_event(correlation):

    result = correlation.correlate([event()])

    assert len(result) == 1
    assert result[0]["event_count"] == 1


def test_duplicate_events(correlation):

    result = correlation.correlate(
        [event(), event()]
    )

    assert result[0]["event_count"] == 1


def test_conflicting_duplicates(correlation):

    with pytest.raises(ValueError):

        correlation.correlate([
            event(score=0.5),
            event(score=0.9),
        ])


def test_asset_separation(correlation):

    result = correlation.correlate([
        event("e1", asset="a1"),
        event("e2", asset="a2"),
    ])

    assert len(result) == 2


def test_time_window_separation(correlation):

    result = correlation.correlate([
        event("e1"),
        event(
            "e2",
            timestamp="2026-01-01T12:10:00+00:00",
        ),
    ])

    assert len(result) == 2


def test_unknown_source(correlation):

    with pytest.raises(ValueError):

        correlation.correlate([
            event(source="unknown")
        ])


def test_invalid_event_score(correlation):

    with pytest.raises(ValueError):

        correlation.correlate([
            event(score=1.5)
        ])


def test_timezone_required(correlation):

    with pytest.raises(ValueError):

        correlation.correlate([
            event(timestamp="2026-01-01T12:00:00")
        ])


def test_anomaly_priority_cap(correlation):

    result = correlation.correlate([
        event(
            source="network_anomaly",
            score=1,
        )
    ])[0]

    assert result["priority_score"] <= 20
    assert result["priority"] == "LOW"


def test_intrusion_family_deduplication(correlation):

    result = correlation.correlate([
        event("e1", source="intrusion_binary"),
        event("e2", source="intrusion_multiclass"),
    ])[0]

    assert result["evidence_families"] == ["intrusion"]


def test_corroboration(correlation):

    first = correlation.correlate([
        event("e1")
    ])[0]

    second = correlation.correlate([
        event("e1"),
        event("e2", source="malware"),
    ])[0]

    assert second["priority_score"] > first["priority_score"]


def test_human_review(correlation):

    result = correlation.correlate([event()])[0]

    assert result["human_review_required"]
    assert not result["automated_blocking"]


def test_invalid_window():

    with pytest.raises(ValueError):
        ThreatCorrelationEngine(0)


def test_graph_entity(graph):

    node = graph.add_entity("test", "asset")

    assert node == "asset:test"


def test_graph_relation(graph):

    first = graph.add_entity("a", "asset")
    second = graph.add_entity("b", "product")

    graph.add_relation(first, second, "uses")

    assert graph.statistics()["edges"] == 1


def test_unknown_graph_node(graph):

    with pytest.raises(ValueError):
        graph.add_relation("a", "b", "uses")


def test_vulnerability_graph(graph):

    graph.add_vulnerability({
        "cve_id": "CVE-2025-1000",
        "vendor": "Vendor",
        "product": "Product",
        "weaknesses": ["CWE-79"],
        "known_exploited": True,
    })

    assert graph.statistics()["nodes"] == 5


def test_technique_graph(graph):

    graph.add_technique({
        "technique_id": "T1000",
        "name": "Synthetic",
        "tactics": ["execution"],
        "platforms": ["Linux"],
    })

    assert graph.statistics()["nodes"] == 3


def test_graph_duplicate_relation(graph):

    first = graph.add_entity("a", "asset")
    second = graph.add_entity("b", "product")

    graph.add_relation(first, second, "uses")
    graph.add_relation(first, second, "uses")

    assert graph.statistics()["edges"] == 1


def test_graph_neighbors(graph):

    first = graph.add_entity("a", "asset")
    second = graph.add_entity("b", "product")

    graph.add_relation(first, second, "uses")

    assert graph.neighbors(first)[0]["node"] == second


def test_graph_unknown_neighbors(graph):

    assert graph.neighbors("unknown") == []


def test_graph_persistence(graph):

    graph.add_technique({
        "technique_id": "T1000",
        "tactics": ["execution"],
    })

    restored = ThreatKnowledgeGraph.restore(
        graph.export()
    )

    assert restored.statistics() == graph.statistics()


def test_graph_no_invented_mapping(graph):

    graph.add_vulnerability({
        "cve_id": "CVE-2025-1000"
    })

    graph.add_technique({
        "technique_id": "T1000"
    })

    assert graph.statistics()["edges"] == 0
