
import hashlib

import pytest

from cyberlytics.ingestion.inspector import DatasetInspector

from cyberlytics.ingestion.unsw_nb15 import (
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    IDENTIFIER_COLUMNS,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    validate_columns,
)


@pytest.fixture
def sample_csv(tmp_path):

    path = tmp_path / "sample.csv"

    path.write_text(
        "id,value,label\n"
        "1,10.5,0\n"
        "2,20.5,1\n"
        "3,30.5,0\n",
        encoding="utf-8",
    )

    return path


def test_csv_inspection(sample_csv):

    result = DatasetInspector().inspect_csv(
        sample_csv
    )

    assert result["rows"] == 3
    assert result["columns"] == 3
    assert result["filename"] == "sample.csv"
    assert result["size_bytes"] > 0


def test_csv_checksum(sample_csv):

    result = DatasetInspector().inspect_csv(
        sample_csv
    )

    expected = hashlib.sha256(
        sample_csv.read_bytes()
    ).hexdigest()

    assert result["sha256"] == expected


def test_missing_csv(tmp_path):

    with pytest.raises(FileNotFoundError):

        DatasetInspector().inspect_csv(
            tmp_path / "missing.csv"
        )


def test_empty_csv(tmp_path):

    path = tmp_path / "empty.csv"
    path.touch()

    with pytest.raises(ValueError):

        DatasetInspector().inspect_csv(path)


def test_matching_schemas(sample_csv):

    inspector = DatasetInspector()

    info = inspector.inspect_csv(sample_csv)

    result = inspector.compare_schemas(
        info,
        info,
    )

    assert result["same_columns"]
    assert result["same_order"]
    assert result["dtype_mismatches"] == {}


def test_different_schemas(sample_csv, tmp_path):

    second = tmp_path / "second.csv"

    second.write_text(
        "id,price,label\n1,10,0\n",
        encoding="utf-8",
    )

    inspector = DatasetInspector()

    result = inspector.compare_schemas(
        inspector.inspect_csv(sample_csv),
        inspector.inspect_csv(second),
    )

    assert not result["same_columns"]
    assert "price" in result["missing_from_first"]
    assert "value" in result["missing_from_second"]


def test_unsw_schema():

    validate_columns(EXPECTED_COLUMNS)

    assert len(EXPECTED_COLUMNS) == 45
    assert len(FEATURE_COLUMNS) == 42
    assert len(NUMERICAL_FEATURES) == 39
    assert len(CATEGORICAL_FEATURES) == 3


def test_missing_unsw_column():

    columns = list(EXPECTED_COLUMNS)
    columns.remove("label")

    with pytest.raises(ValueError):

        validate_columns(columns)


def test_unexpected_unsw_column():

    columns = list(EXPECTED_COLUMNS)
    columns.append("unknown_feature")

    with pytest.raises(ValueError):

        validate_columns(columns)


def test_target_leakage_exclusion():

    assert not set(TARGET_COLUMNS).intersection(
        FEATURE_COLUMNS
    )

    assert not set(IDENTIFIER_COLUMNS).intersection(
        FEATURE_COLUMNS
    )

    assert set(NUMERICAL_FEATURES).isdisjoint(
        CATEGORICAL_FEATURES
    )
