
from pathlib import Path

import duckdb


class AnalyticalDatabase:

    TABLES = {
        "intrusion_train",
        "intrusion_validation",
        "intrusion_test",
    }

    def __init__(
        self,
        database_path,
        threads=2,
        memory_limit="2GB",
    ):

        self.database_path = Path(database_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.connection = duckdb.connect(
            str(self.database_path),
            config={
                "threads": str(threads),
                "memory_limit": memory_limit,
            },
        )

    def import_parquet(
        self,
        table,
        parquet_path,
    ):

        if table not in self.TABLES:
            raise ValueError(
                "Unsupported table name"
            )

        self.connection.execute(
            f"""
            CREATE OR REPLACE TABLE {table}
            AS SELECT * FROM read_parquet(?)
            """,
            [str(parquet_path)],
        )

    def count(self, table):

        if table not in self.TABLES:
            raise ValueError(
                "Unsupported table name"
            )

        return self.connection.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

    def class_distribution(self, table):

        if table not in self.TABLES:
            raise ValueError(
                "Unsupported table name"
            )

        return self.connection.execute(
            f"""
            SELECT
                attack_cat,
                COUNT(*) AS records
            FROM {table}
            GROUP BY attack_cat
            ORDER BY records DESC
            """
        ).fetchall()

    def close(self):

        self.connection.close()
