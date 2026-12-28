
import csv
import gzip
import io
import json
import math
import re


CVE_PATTERN = re.compile(r"^CVE-\d{4}-\d{4,}$")


def valid_cve(value):

    return bool(
        CVE_PATTERN.fullmatch(str(value))
    )


def english_description(descriptions):

    for item in descriptions:

        if item.get("lang") == "en":
            return item.get("value", "")

    return ""


def parse_nvd(payload):

    document = json.loads(payload)

    records = []

    for item in document["vulnerabilities"]:

        cve = item["cve"]

        cve_id = cve.get("id")

        if not valid_cve(cve_id):
            continue

        if cve.get("vulnStatus") == "Rejected":
            continue

        cvss_score = None
        cvss_severity = None
        cvss_version = None
        cvss_vector = None

        metrics = cve.get("metrics", {})

        for key in [
            "cvssMetricV40",
            "cvssMetricV31",
            "cvssMetricV30",
            "cvssMetricV2",
        ]:

            entries = metrics.get(key, [])

            if not entries:
                continue

            entry = next(
                (
                    value for value in entries
                    if value.get("type") == "Primary"
                ),
                entries[0],
            )

            data = entry.get("cvssData", {})

            cvss_score = data.get("baseScore")

            cvss_severity = data.get(
                "baseSeverity",
                entry.get("baseSeverity"),
            )

            cvss_version = data.get("version")

            cvss_vector = data.get("vectorString")

            break

        weaknesses = sorted({
            description["value"]
            for weakness in cve.get("weaknesses", [])
            for description in weakness.get("description", [])
            if description.get("value", "").startswith("CWE-")
        })

        records.append({
            "cve_id": cve_id,
            "description": english_description(
                cve.get("descriptions", [])
            ),
            "published": cve.get("published"),
            "last_modified": cve.get("lastModified"),
            "status": cve.get("vulnStatus"),
            "cvss_score": cvss_score,
            "cvss_severity": cvss_severity,
            "cvss_version": cvss_version,
            "cvss_vector": cvss_vector,
            "weaknesses": weaknesses,
        })

    return records


def parse_cisa(payload):

    document = json.loads(payload)

    records = []

    for item in document["vulnerabilities"]:

        cve_id = item.get("cveID")

        if not valid_cve(cve_id):
            continue

        records.append({
            "cve_id": cve_id,
            "vendor": item.get("vendorProject"),
            "product": item.get("product"),
            "vulnerability_name": item.get("vulnerabilityName"),
            "description": item.get("shortDescription"),
            "date_added": item.get("dateAdded"),
            "due_date": item.get("dueDate"),
            "required_action": item.get("requiredAction"),
            "ransomware_use": item.get(
                "knownRansomwareCampaignUse",
                "Unknown",
            ),
            "known_exploited": True,
        })

    return records


def parse_epss(payload):

    records = []

    score_date = None

    with gzip.GzipFile(
        fileobj=io.BytesIO(payload)
    ) as compressed:

        with io.TextIOWrapper(
            compressed,
            encoding="utf-8",
        ) as stream:

            first_line = stream.readline()

            if first_line.startswith("#"):

                match = re.search(
                    r"score_date:(\d{4}-\d{2}-\d{2})",
                    first_line,
                )

                if match:
                    score_date = match.group(1)

                reader = csv.DictReader(stream)

            else:

                reader = csv.DictReader(
                    stream,
                    fieldnames=next(
                        csv.reader([first_line])
                    ),
                )

            for item in reader:

                cve_id = item.get("cve")

                if not valid_cve(cve_id):
                    continue

                try:

                    score = float(item["epss"])
                    percentile = float(item["percentile"])

                except (KeyError, TypeError, ValueError):
                    continue

                if not (
                    math.isfinite(score)
                    and math.isfinite(percentile)
                    and 0 <= score <= 1
                    and 0 <= percentile <= 1
                ):
                    continue

                records.append({
                    "cve_id": cve_id,
                    "epss_score": score,
                    "epss_percentile": percentile,
                    "epss_date": score_date,
                })

    return records


def parse_mitre(payload):

    document = json.loads(payload)

    records = []

    for item in document["objects"]:

        if item.get("type") != "attack-pattern":
            continue

        if item.get("revoked", False):
            continue

        if item.get("x_mitre_deprecated", False):
            continue

        technique_id = next(
            (
                reference.get("external_id")
                for reference in item.get(
                    "external_references", []
                )
                if reference.get("source_name") == "mitre-attack"
            ),
            None,
        )

        if not technique_id:
            continue

        records.append({
            "technique_id": technique_id,
            "stix_id": item["id"],
            "name": item.get("name", ""),
            "description": item.get("description", ""),
            "tactics": sorted({
                phase["phase_name"]
                for phase in item.get("kill_chain_phases", [])
                if phase.get("kill_chain_name") == "mitre-attack"
            }),
            "platforms": item.get("x_mitre_platforms", []),
            "is_subtechnique": item.get(
                "x_mitre_is_subtechnique",
                False,
            ),
            "modified": item.get("modified"),
        })

    return records


def enrich_vulnerabilities(nvd, cisa, epss):

    nvd_index = {
        item["cve_id"]: item
        for item in nvd
    }

    cisa_index = {
        item["cve_id"]: item
        for item in cisa
    }

    epss_index = {
        item["cve_id"]: item
        for item in epss
    }

    identifiers = sorted(
        set(nvd_index) | set(cisa_index)
    )

    enriched = []

    for cve_id in identifiers:

        vulnerability = nvd_index.get(cve_id, {})
        exploitation = cisa_index.get(cve_id, {})
        prediction = epss_index.get(cve_id, {})

        enriched.append({
            "cve_id": cve_id,
            "description": (
                vulnerability.get("description")
                or exploitation.get("description")
                or ""
            ),
            "published": vulnerability.get("published"),
            "last_modified": vulnerability.get("last_modified"),
            "cvss_score": vulnerability.get("cvss_score"),
            "cvss_severity": vulnerability.get("cvss_severity"),
            "cvss_version": vulnerability.get("cvss_version"),
            "cvss_vector": vulnerability.get("cvss_vector"),
            "weaknesses": vulnerability.get("weaknesses", []),
            "known_exploited": cve_id in cisa_index,
            "vendor": exploitation.get("vendor"),
            "product": exploitation.get("product"),
            "required_action": exploitation.get("required_action"),
            "due_date": exploitation.get("due_date"),
            "ransomware_use": exploitation.get("ransomware_use"),
            "epss_score": prediction.get("epss_score"),
            "epss_percentile": prediction.get("epss_percentile"),
            "epss_date": prediction.get("epss_date"),
            "nvd_available": cve_id in nvd_index,
            "epss_available": cve_id in epss_index,
        })

    return enriched
