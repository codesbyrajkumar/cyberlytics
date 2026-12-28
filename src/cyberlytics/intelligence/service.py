
import duckdb
import re


class ThreatIntelligenceService:

    def __init__(self, database_path):

        self.connection = duckdb.connect(
            str(database_path),
            read_only=True,
        )

        self.connection.execute("SET threads=2")
        self.connection.execute("SET memory_limit='2GB'")

    def validate_limit(self, limit):

        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Limit must be between 1 and 1000")

        return limit

    def records(self, query, parameters=None):

        cursor = self.connection.execute(
            query,
            parameters or [],
        )

        columns = [
            item[0]
            for item in cursor.description
        ]

        return [
            dict(zip(columns, row))
            for row in cursor.fetchall()
        ]

    def get_cve(self, cve_id):

        cve_id = str(cve_id).strip().upper()

        if not re.fullmatch(
            r"CVE-\d{4}-\d{4,}",
            cve_id,
        ):
            raise ValueError("Invalid CVE identifier")

        records = self.records(
            "SELECT * FROM vulnerabilities "
            "WHERE cve_id = ?",
            [cve_id],
        )

        return records[0] if records else None

    def search_vulnerabilities(self, query, limit=50):

        limit = self.validate_limit(limit)

        query = str(query).strip()

        if not query or len(query) > 200:
            raise ValueError("Invalid search query")

        return self.records(
            """
            SELECT *
            FROM vulnerabilities
            WHERE contains(lower(cve_id), lower(?))
               OR contains(lower(description), lower(?))
               OR contains(lower(coalesce(vendor, '')), lower(?))
               OR contains(lower(coalesce(product, '')), lower(?))
            ORDER BY known_exploited DESC,
                     epss_score DESC NULLS LAST,
                     cvss_score DESC NULLS LAST
            LIMIT ?
            """,
            [query, query, query, query, limit],
        )

    def known_exploited(self, limit=50):

        return self.records(
            """
            SELECT *
            FROM vulnerabilities
            WHERE known_exploited = TRUE
            ORDER BY epss_score DESC NULLS LAST,
                     cvss_score DESC NULLS LAST
            LIMIT ?
            """,
            [self.validate_limit(limit)],
        )

    def high_epss(self, minimum=0.5, limit=50):

        if not 0 <= minimum <= 1:
            raise ValueError("Invalid EPSS threshold")

        return self.records(
            """
            SELECT *
            FROM vulnerabilities
            WHERE epss_score >= ?
            ORDER BY epss_score DESC
            LIMIT ?
            """,
            [minimum, self.validate_limit(limit)],
        )

    def critical_vulnerabilities(self, limit=50):

        return self.records(
            """
            SELECT *
            FROM vulnerabilities
            WHERE cvss_score >= 9
            ORDER BY known_exploited DESC,
                     epss_score DESC NULLS LAST
            LIMIT ?
            """,
            [self.validate_limit(limit)],
        )

    def search_techniques(self, query, limit=50):

        query = str(query).strip()

        if not query or len(query) > 200:
            raise ValueError("Invalid search query")

        return self.records(
            """
            SELECT *
            FROM attack_techniques
            WHERE contains(lower(technique_id), lower(?))
               OR contains(lower(name), lower(?))
               OR contains(lower(description), lower(?))
            ORDER BY technique_id
            LIMIT ?
            """,
            [
                query,
                query,
                query,
                self.validate_limit(limit),
            ],
        )

    def get_technique(self, technique_id):

        records = self.records(
            "SELECT * FROM attack_techniques "
            "WHERE technique_id = ?",
            [str(technique_id).strip().upper()],
        )

        return records[0] if records else None

    def statistics(self):

        return self.records(
            """
            SELECT
                COUNT(*) AS total_vulnerabilities,
                COUNT(*) FILTER (
                    WHERE known_exploited
                ) AS known_exploited,
                COUNT(*) FILTER (
                    WHERE cvss_score >= 9
                ) AS critical_vulnerabilities,
                COUNT(*) FILTER (
                    WHERE epss_score >= 0.5
                ) AS high_epss_vulnerabilities,
                COUNT(*) FILTER (
                    WHERE cvss_score IS NULL
                ) AS missing_cvss,
                COUNT(*) FILTER (
                    WHERE epss_score IS NULL
                ) AS missing_epss
            FROM vulnerabilities
            """
        )[0]

    def close(self):

        self.connection.close()
