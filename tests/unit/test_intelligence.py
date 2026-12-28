
import json
import gzip
import httpx
import pytest
import duckdb

from cyberlytics.storage.manager import StorageManager

from cyberlytics.intelligence.feeds import (
    IntelligenceFeedClient,
)

from cyberlytics.intelligence.parsers import (
    valid_cve,
    parse_nvd,
    parse_cisa,
    parse_epss,
    parse_mitre,
    enrich_vulnerabilities,
)

from cyberlytics.intelligence.service import (
    ThreatIntelligenceService,
)


CVE = "CVE-2025-12345"


@pytest.fixture
def nvd():

    return json.dumps({
        "vulnerabilities": [{
            "cve": {
                "id": CVE,
                "descriptions": [{
                    "lang": "en",
                    "value": "Synthetic vulnerability",
                }],
                "metrics": {
                    "cvssMetricV31": [{
                        "type": "Primary",
                        "cvssData": {
                            "version": "3.1",
                            "baseScore": 9.8,
                            "baseSeverity": "CRITICAL",
                        },
                    }],
                },
            },
        }],
    }).encode()


@pytest.fixture
def cisa():

    return json.dumps({
        "vulnerabilities": [{
            "cveID": CVE,
            "vendorProject": "Synthetic Vendor",
            "product": "Synthetic Product",
            "knownRansomwareCampaignUse": "Unknown",
        }],
    }).encode()


@pytest.fixture
def epss():

    return gzip.compress(
        (
            "#model_version:test,score_date:2025-01-01\n"
            "cve,epss,percentile\n"
            f"{CVE},0.8,0.99\n"
        ).encode()
    )


@pytest.fixture
def mitre():

    return json.dumps({
        "objects": [{
            "type": "attack-pattern",
            "id": "attack-pattern--synthetic",
            "name": "Synthetic Technique",
            "external_references": [{
                "source_name": "mitre-attack",
                "external_id": "T1059",
            }],
            "kill_chain_phases": [{
                "kill_chain_name": "mitre-attack",
                "phase_name": "execution",
            }],
        }],
    }).encode()


def test_valid_cve():

    assert valid_cve(CVE)


def test_invalid_cve():

    assert not valid_cve("INVALID")


def test_nvd_parser(nvd):

    result = parse_nvd(nvd)

    assert len(result) == 1
    assert result[0]["cve_id"] == CVE
    assert result[0]["cvss_score"] == 9.8


def test_cisa_parser(cisa):

    result = parse_cisa(cisa)

    assert result[0]["known_exploited"] is True


def test_epss_parser(epss):

    result = parse_epss(epss)

    assert result[0]["epss_score"] == 0.8


def test_epss_date(epss):

    assert parse_epss(epss)[0]["epss_date"] == "2025-01-01"


def test_invalid_epss():

    payload = gzip.compress(
        (
            "cve,epss,percentile\n"
            f"{CVE},1.5,0.9\n"
        ).encode()
    )

    assert parse_epss(payload) == []


def test_mitre_parser(mitre):

    result = parse_mitre(mitre)

    assert result[0]["technique_id"] == "T1059"


def test_revoked_mitre(mitre):

    document = json.loads(mitre)

    document["objects"][0]["revoked"] = True

    assert parse_mitre(json.dumps(document)) == []


def test_enrichment(nvd, cisa, epss):

    records = enrich_vulnerabilities(
        parse_nvd(nvd),
        parse_cisa(cisa),
        parse_epss(epss),
    )

    assert len(records) == 1
    assert records[0]["known_exploited"]
    assert records[0]["cvss_score"] == 9.8
    assert records[0]["epss_score"] == 0.8


def test_missing_intelligence(cisa):

    records = enrich_vulnerabilities(
        [],
        parse_cisa(cisa),
        [],
    )

    assert records[0]["cvss_score"] is None
    assert records[0]["epss_score"] is None


def test_unknown_source(tmp_path):

    client = IntelligenceFeedClient(
        StorageManager(tmp_path)
    )

    with pytest.raises(ValueError):
        client.request("unknown")


def test_snapshot_persistence(tmp_path, cisa):

    client = IntelligenceFeedClient(
        StorageManager(tmp_path)
    )

    manifest = client.persist(
        "cisa",
        cisa,
        "json",
    )

    assert client.recover("cisa") == manifest


def test_snapshot_corruption(tmp_path, cisa):

    storage = StorageManager(tmp_path)

    client = IntelligenceFeedClient(storage)

    manifest = client.persist(
        "cisa",
        cisa,
        "json",
    )

    storage.write_bytes(
        manifest["relative_path"],
        b"corrupted",
    )

    with pytest.raises(ValueError):
        client.recover("cisa")


def test_mock_download(tmp_path, cisa):

    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=cisa,
            headers={
                "content-type": "application/json",
            },
        )
    )

    client = IntelligenceFeedClient(
        StorageManager(tmp_path),
        transport=transport,
    )

    assert client.fetch("cisa")["source"] == "cisa"


def test_download_limit(tmp_path):

    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=b"x" * 100,
        )
    )

    client = IntelligenceFeedClient(
        StorageManager(tmp_path),
        transport=transport,
        max_bytes=10,
        retries=1,
    )

    with pytest.raises(RuntimeError):
        client.request("cisa")


@pytest.fixture
def service(tmp_path):

    path = tmp_path / "test.duckdb"

    connection = duckdb.connect(str(path))

    connection.execute("""
        CREATE TABLE vulnerabilities (
            cve_id VARCHAR,
            description VARCHAR,
            vendor VARCHAR,
            product VARCHAR,
            known_exploited BOOLEAN,
            epss_score DOUBLE,
            cvss_score DOUBLE
        )
    """)

    connection.execute(
        "INSERT INTO vulnerabilities VALUES "
        "(?, ?, ?, ?, ?, ?, ?)",
        [
            CVE,
            "Synthetic vulnerability",
            "Vendor",
            "Product",
            True,
            0.8,
            9.8,
        ],
    )

    connection.execute("""
        CREATE TABLE attack_techniques (
            technique_id VARCHAR,
            name VARCHAR,
            description VARCHAR
        )
    """)

    connection.execute(
        "INSERT INTO attack_techniques VALUES "
        "('T1059', 'Synthetic Technique', 'Test description')"
    )

    connection.close()

    instance = ThreatIntelligenceService(path)

    yield instance

    instance.close()


def test_cve_lookup(service):

    assert service.get_cve(CVE)["cve_id"] == CVE


def test_missing_cve(service):

    assert service.get_cve("CVE-2025-99999") is None


def test_invalid_cve_lookup(service):

    with pytest.raises(ValueError):
        service.get_cve("invalid")


def test_vulnerability_search(service):

    assert len(
        service.search_vulnerabilities("synthetic")
    ) == 1


def test_search_parameterization(service):

    assert service.search_vulnerabilities(
        "' OR 1=1 --"
    ) == []


def test_known_exploited(service):

    assert len(service.known_exploited()) == 1


def test_high_epss(service):

    assert len(service.high_epss(0.5)) == 1


def test_invalid_epss_threshold(service):

    with pytest.raises(ValueError):
        service.high_epss(2)


def test_critical_vulnerabilities(service):

    assert len(
        service.critical_vulnerabilities()
    ) == 1


def test_technique_lookup(service):

    assert service.get_technique(
        "T1059"
    )["technique_id"] == "T1059"


def test_technique_search(service):

    assert len(
        service.search_techniques("synthetic")
    ) == 1


def test_invalid_limit(service):

    with pytest.raises(ValueError):
        service.known_exploited(limit=0)


def test_statistics(service):

    assert service.statistics()[
        "total_vulnerabilities"
    ] == 1
