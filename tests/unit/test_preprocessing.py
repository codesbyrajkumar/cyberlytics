
import polars as pl
import pytest

from cyberlytics.preprocessing.normalizer import (
    DataNormalizer,
)

from cyberlytics.preprocessing.sampling import (
    StratifiedSampler,
)

from cyberlytics.storage.manager import StorageManager
from cyberlytics.storage.parquet import ParquetStore

from cyberlytics.database.analytics import (
    AnalyticalDatabase,
)


@pytest.fixture
def sample_frame():

    return pl.DataFrame({
        "x": list(range(100)),
        "attack_cat": (
            ["Normal"] * 50
            + ["Generic"] * 50
        ),
        "label": [0] * 50 + [1] * 50,
    })


def test_numerical_normalization():

    frame = pl.DataFrame({
        "x": [
            1.0,
            float("nan"),
            float("inf"),
        ]
    })

    result = DataNormalizer().normalize(
        frame,
        ["x"],
        [],
    )

    assert result["x"].null_count() == 2


def test_categorical_normalization():

    frame = pl.DataFrame({
        "proto": [" TCP ", "UDP", ""]
    })

    result = DataNormalizer().normalize(
        frame,
        [],
        ["proto"],
    )

    assert result["proto"].to_list() == [
        "tcp",
        "udp",
        None,
    ]


def test_duplicate_removal():

    frame = pl.DataFrame({
        "x": [1, 1, 2],
        "label": [0, 0, 1],
    })

    result, report = (
        DataNormalizer().clean_training(
            frame,
            ["x"],
            ["label"],
        )
    )

    assert result.height == 2
    assert report["duplicate_rows_removed"] == 1


def test_conflict_removal():

    frame = pl.DataFrame({
        "x": [1, 1, 2],
        "label": [0, 1, 1],
    })

    result, report = (
        DataNormalizer().clean_training(
            frame,
            ["x"],
            ["label"],
        )
    )

    assert result.height == 1
    assert report["conflicting_rows_removed"] == 2


def test_sampling_size(sample_frame):

    result = StratifiedSampler().sample(
        sample_frame,
        max_samples=40,
    )

    assert result.height == 40


def test_sampling_reproducibility(sample_frame):

    sampler = StratifiedSampler(seed=42)

    first = sampler.sample(
        sample_frame,
        max_samples=40,
    )

    second = sampler.sample(
        sample_frame,
        max_samples=40,
    )

    assert first.equals(second)


def test_sampling_distribution(sample_frame):

    result = StratifiedSampler().sample(
        sample_frame,
        max_samples=40,
    )

    assert result.filter(
        pl.col("label") == 0
    ).height == 20


def test_small_dataset_sampling(sample_frame):

    result = StratifiedSampler().sample(
        sample_frame,
        max_samples=500,
    )

    assert result.equals(sample_frame)


def test_invalid_sampling_size(sample_frame):

    with pytest.raises(ValueError):

        StratifiedSampler().sample(
            sample_frame,
            max_samples=0,
        )


def test_split_sizes(sample_frame):

    train, validation = StratifiedSampler().split(
        sample_frame,
    )

    assert train.height == 80
    assert validation.height == 20


def test_split_independence(sample_frame):

    train, validation = StratifiedSampler().split(
        sample_frame,
    )

    assert set(
        train["x"].to_list()
    ).isdisjoint(
        validation["x"].to_list()
    )


def test_parquet_roundtrip(
    tmp_path,
    sample_frame,
):

    storage = StorageManager(tmp_path)

    store = ParquetStore(storage)

    info = store.write(
        sample_frame,
        "sample.parquet",
    )

    assert info["rows"] == 100

    restored = store.read(
        "sample.parquet"
    )

    assert restored.equals(sample_frame)


def test_parquet_lazy_scan(
    tmp_path,
    sample_frame,
):

    store = ParquetStore(
        StorageManager(tmp_path)
    )

    store.write(
        sample_frame,
        "sample.parquet",
    )

    assert store.scan(
        "sample.parquet"
    ).collect().height == 100


def test_duckdb_import(
    tmp_path,
    sample_frame,
):

    path = tmp_path / "sample.parquet"

    sample_frame.write_parquet(path)

    database = AnalyticalDatabase(
        tmp_path / "test.duckdb"
    )

    try:

        database.import_parquet(
            "intrusion_train",
            path,
        )

        assert database.count(
            "intrusion_train"
        ) == 100

    finally:

        database.close()


def test_duckdb_invalid_table(tmp_path):

    database = AnalyticalDatabase(
        tmp_path / "test.duckdb"
    )

    try:

        with pytest.raises(ValueError):

            database.count("invalid_table")

    finally:

        database.close()


def test_duckdb_distribution(
    tmp_path,
    sample_frame,
):

    path = tmp_path / "sample.parquet"

    sample_frame.write_parquet(path)

    database = AnalyticalDatabase(
        tmp_path / "test.duckdb"
    )

    try:

        database.import_parquet(
            "intrusion_train",
            path,
        )

        result = dict(
            database.class_distribution(
                "intrusion_train"
            )
        )

        assert result == {
            "Normal": 50,
            "Generic": 50,
        }

    finally:

        database.close()
