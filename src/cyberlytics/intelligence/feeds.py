
import json
import time
import hashlib
import httpx

from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse
from uuid import uuid4


SOURCE_URLS = {
    "nvd": "https://services.nvd.nist.gov/rest/json/cves/2.0",
    "cisa": "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json",
    "epss": "https://epss.empiricalsecurity.com/epss_scores-current.csv.gz",
    "mitre": "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json",
}


class IntelligenceFeedClient:

    def __init__(
        self,
        storage,
        timeout=120,
        retries=3,
        max_bytes=100 * 1024**2,
        transport=None,
    ):

        self.storage = storage
        self.timeout = timeout
        self.retries = retries
        self.max_bytes = max_bytes
        self.transport = transport

    def request(self, source, params=None):

        if source not in SOURCE_URLS:
            raise ValueError("Unknown intelligence source")

        url = SOURCE_URLS[source]

        last_error = None

        for attempt in range(self.retries):

            try:

                with httpx.Client(
                    timeout=self.timeout,
                    follow_redirects=False,
                    transport=self.transport,
                    headers={
                        "User-Agent": "Cyberlytics-Research/1.0",
                        "Accept-Encoding": "identity",
                    },
                ) as client:

                    with client.stream(
                        "GET",
                        url,
                        params=params,
                    ) as response:

                        response.raise_for_status()

                        content_type = response.headers.get(
                            "content-type", ""
                        )

                        if "text/html" in content_type.lower():
                            raise ValueError("Unexpected HTML response")

                        payload = bytearray()

                        for chunk in response.iter_bytes():

                            payload.extend(chunk)

                            if len(payload) > self.max_bytes:
                                raise ValueError("Download limit exceeded")

                        if not payload:
                            raise ValueError("Empty feed")

                        return bytes(payload)

            except (httpx.HTTPError, ValueError) as error:

                last_error = error

                if attempt + 1 < self.retries:
                    time.sleep(2 ** (attempt + 1))

        raise RuntimeError(
            f"Feed acquisition failed: {source}: {last_error}"
        )

    def persist(self, source, payload, extension, metadata=None):

        if source not in SOURCE_URLS:
            raise ValueError("Unknown source")

        if extension not in {"json", "csv.gz"}:
            raise ValueError("Unsupported snapshot format")

        snapshot_id = uuid4().hex

        path = (
            f"feeds/snapshots/{source}/"
            f"{snapshot_id}.{extension}"
        )

        self.storage.write_bytes(path, payload)

        checksum = hashlib.sha256(payload).hexdigest()

        if not self.storage.verify(path, checksum):
            raise RuntimeError("Snapshot checksum mismatch")

        manifest = {
            "source": source,
            "source_url": SOURCE_URLS[source],
            "snapshot_id": snapshot_id,
            "relative_path": path,
            "sha256": checksum,
            "size_bytes": len(payload),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        }

        self.storage.write_json(
            f"feeds/metadata/{source}_latest.json",
            manifest,
        )

        return manifest

    def recover(self, source):

        manifest = self.storage.read_json(
            f"feeds/metadata/{source}_latest.json"
        )

        if manifest["source"] != source:
            raise ValueError("Snapshot source mismatch")

        if not self.storage.verify(
            manifest["relative_path"],
            manifest["sha256"],
        ):
            raise ValueError("Snapshot checksum mismatch")

        return manifest

    def fetch(self, source):

        if source == "nvd":
            return self.fetch_nvd()

        if source == "epss":

            original_url = SOURCE_URLS["epss"]
            last_error = None

            try:

                for offset in range(8):

                    date = (
                        datetime.now(timezone.utc)
                        - timedelta(days=offset)
                    ).strftime("%Y-%m-%d")

                    SOURCE_URLS["epss"] = (
                        "https://epss.empiricalsecurity.com/"
                        f"epss_scores-{date}.csv.gz"
                    )

                    try:

                        payload = self.request(source)
                        break

                    except RuntimeError as error:

                        last_error = error

                else:

                    raise RuntimeError(
                        f"No recent EPSS snapshot available: {last_error}"
                    )

                if not payload.startswith(bytes([31, 139])):
                    raise ValueError("Invalid EPSS gzip payload")

                return self.persist(
                    source,
                    payload,
                    "csv.gz",
                    metadata={"score_date": date},
                )

            finally:

                SOURCE_URLS["epss"] = original_url

        payload = self.request(source)

        extension = "csv.gz" if source == "epss" else "json"

        if extension == "json":

            document = json.loads(payload)

            if source == "cisa" and not document.get("vulnerabilities"):
                raise ValueError("Invalid CISA catalog")

            if source == "mitre" and not document.get("objects"):
                raise ValueError("Invalid MITRE bundle")

        elif not payload.startswith(bytes([31, 139])):

            raise ValueError("Invalid EPSS gzip payload")

        return self.persist(
            source,
            payload,
            extension,
        )

    def fetch_nvd(
        self,
        lookback_days=30,
        page_size=2000,
        max_pages=20,
        interval=6,
    ):

        if not 1 <= lookback_days <= 120:
            raise ValueError("Invalid NVD date range")

        if not 1 <= page_size <= 2000:
            raise ValueError("Invalid page size")

        end = datetime.now(timezone.utc)
        start = end - timedelta(days=lookback_days)

        vulnerabilities = []
        start_index = 0
        total = None

        for page in range(max_pages):

            if page:
                time.sleep(interval)

            payload = self.request(
                "nvd",
                params={
                    "lastModStartDate": start.isoformat(
                        timespec="milliseconds"
                    ),
                    "lastModEndDate": end.isoformat(
                        timespec="milliseconds"
                    ),
                    "resultsPerPage": page_size,
                    "startIndex": start_index,
                },
            )

            document = json.loads(payload)

            records = document["vulnerabilities"]

            total = int(document["totalResults"])

            vulnerabilities.extend(records)

            start_index += len(records)

            print(
                f"NVD page {page + 1}: "
                f"{start_index}/{total}",
                flush=True,
            )

            if start_index >= total:
                break

            if not records:
                raise RuntimeError("Incomplete NVD pagination")

        unique = {
            item["cve"]["id"]: item
            for item in vulnerabilities
        }

        snapshot = {
            "vulnerabilities": list(unique.values()),
            "totalResults": total,
            "complete": start_index >= total,
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
        }

        return self.persist(
            "nvd",
            json.dumps(
                snapshot,
                ensure_ascii=False,
            ).encode("utf-8"),
            "json",
            metadata={
                "records": len(unique),
                "complete": snapshot["complete"],
                "lookback_days": lookback_days,
            },
        )
