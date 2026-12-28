
from pathlib import Path

import duckdb


class IntelligenceRepository:

    STATISTIC_TABLES = (
        "nvd_vulnerabilities",
        "known_exploited_vulnerabilities",
        "epss_scores",
        "attack_techniques",
        "vulnerabilities",
    )

    def __init__(self, database_path):

        self.database_path = Path(database_path)

        if not self.database_path.exists():
            raise FileNotFoundError(self.database_path)

        with self._connect() as connection:

            self.tables = {
                row[0]
                for row in connection.execute(
                    "SHOW TABLES"
                ).fetchall()
            }

            if "vulnerabilities" not in self.tables:
                raise ValueError("Vulnerability table missing")

            self.columns = {
                row[0]
                for row in connection.execute(
                    "DESCRIBE vulnerabilities"
                ).fetchall()
            }

        self.id_column = next(
            (
                name for name in ("cve_id", "cve", "id")
                if name in self.columns
            ),
            None,
        )

        if self.id_column is None:
            raise ValueError("CVE identifier column missing")

        self.search_columns = [
            name
            for name in (
                self.id_column,
                "description",
                "title",
                "vendor",
                "product",
            )
            if name in self.columns
        ]

    def _connect(self):

        return duckdb.connect(
            str(self.database_path),
            read_only=True,
        )

    @staticmethod
    def _records(cursor):

        names = [
            column[0]
            for column in cursor.description
        ]

        return [
            dict(zip(names, row))
            for row in cursor.fetchall()
        ]

    def statistics(self):

        result = {}

        with self._connect() as connection:

            for table in self.STATISTIC_TABLES:

                if table in self.tables:

                    result[table] = connection.execute(
                        f'SELECT COUNT(*) FROM "{table}"'
                    ).fetchone()[0]

        return result

    def search(self, query="", limit=20, offset=0):

        if not 1 <= limit <= 100:
            raise ValueError("Invalid limit")

        if not 0 <= offset <= 100000:
            raise ValueError("Invalid offset")

        query = query.strip()

        if len(query) > 160:
            raise ValueError("Query too long")

        conditions = []
        parameters = []

        if query:

            for column in self.search_columns:

                conditions.append(
                    f'contains(lower(CAST("{column}" AS VARCHAR)), lower(?))'
                )

                parameters.append(query)

        sql = "SELECT * FROM vulnerabilities"

        if conditions:

            sql += " WHERE " + " OR ".join(conditions)

        sql += f' ORDER BY "{self.id_column}" LIMIT ? OFFSET ?'

        parameters.extend([limit, offset])

        with self._connect() as connection:

            records = self._records(
                connection.execute(sql, parameters)
            )

        return {
            "records": records,
            "count": len(records),
            "limit": limit,
            "offset": offset,
        }

    def get(self, cve_id):

        with self._connect() as connection:

            records = self._records(
                connection.execute(
                    f"""
                    SELECT * FROM vulnerabilities
                    WHERE "{self.id_column}" = ?
                    LIMIT 1
                    """,
                    [cve_id.upper()],
                )
            )

        return records[0] if records else None
