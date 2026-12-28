
import re

from cyberlytics.ingestion.schemas import DatasetMetadata
from cyberlytics.storage.manager import StorageManager


class DatasetRegistry:

    def __init__(self, storage: StorageManager):

        self.storage = storage
        self.directory = "manifests/datasets"

        self.storage.mkdir(self.directory)

    def _path(self, dataset_id: str) -> str:

        if not re.fullmatch(r"[a-z0-9_-]+", dataset_id):
            raise ValueError("Invalid dataset identifier")

        return f"{self.directory}/{dataset_id}.json"

    def register(
        self,
        metadata: DatasetMetadata,
        overwrite: bool = False,
    ) -> DatasetMetadata:

        path = self._path(metadata.dataset_id)

        if self.storage.exists(path) and not overwrite:
            raise FileExistsError(
                f"Dataset already registered: {metadata.dataset_id}"
            )

        self.storage.write_json(
            path,
            metadata.model_dump(mode="json"),
        )

        return metadata

    def get(self, dataset_id: str) -> DatasetMetadata:

        return DatasetMetadata.model_validate(
            self.storage.read_json(
                self._path(dataset_id)
            )
        )

    def exists(self, dataset_id: str) -> bool:

        return self.storage.exists(
            self._path(dataset_id)
        )

    def list_datasets(
        self,
        category: str | None = None,
    ) -> list[DatasetMetadata]:

        directory = self.storage.resolve(self.directory)

        datasets = [
            self.get(path.stem)
            for path in sorted(directory.glob("*.json"))
        ]

        if category is not None:

            datasets = [
                dataset
                for dataset in datasets
                if dataset.category == category
            ]

        return datasets

    def search(self, query: str) -> list[DatasetMetadata]:

        query = query.casefold()

        results = []

        for dataset in self.list_datasets():

            searchable = " ".join([
                dataset.name,
                dataset.description,
                dataset.category,
                dataset.publisher,
                *dataset.tags,
            ]).casefold()

            if query in searchable:
                results.append(dataset)

        return results
