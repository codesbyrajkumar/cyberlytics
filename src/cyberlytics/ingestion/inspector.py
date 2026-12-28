
import hashlib
from pathlib import Path

import polars as pl


class DatasetInspector:

    def inspect_csv(self, path: str | Path) -> dict:

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError("Dataset is empty")

        frame = pl.scan_csv(
            path,
            infer_schema_length=10000,
        )

        schema = frame.collect_schema()

        row_count = frame.select(
            pl.len()
        ).collect().item()

        if row_count == 0:
            raise ValueError("Dataset contains no records")

        with path.open("rb") as file:
            checksum = hashlib.file_digest(
                file, "sha256"
            ).hexdigest()

        return {
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "rows": row_count,
            "columns": len(schema),
            "column_names": schema.names(),
            "schema": {
                name: str(dtype)
                for name, dtype in schema.items()
            },
            "sha256": checksum,
        }

    def compare_schemas(
        self,
        first: dict,
        second: dict,
    ) -> dict:

        first_columns = set(first["column_names"])
        second_columns = set(second["column_names"])

        common = first_columns & second_columns

        mismatches = {
            name: {
                "first": first["schema"][name],
                "second": second["schema"][name],
            }
            for name in sorted(common)
            if first["schema"][name]
            != second["schema"][name]
        }

        return {
            "same_columns": first_columns == second_columns,
            "same_order": (
                first["column_names"]
                == second["column_names"]
            ),
            "missing_from_first": sorted(
                second_columns - first_columns
            ),
            "missing_from_second": sorted(
                first_columns - second_columns
            ),
            "dtype_mismatches": mismatches,
        }
