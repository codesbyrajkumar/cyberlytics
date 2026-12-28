
import gc

from threading import RLock

from cyberlytics.models.schema import (
    ModelSpecification,
)

from cyberlytics.models.intrusion.persistence import (
    ModelStore,
)


class UnifiedModelRegistry:

    REGISTRY_PATH = "manifests/models/registry.json"

    def __init__(self, storage, max_cached_models=2):

        if max_cached_models < 1:

            raise ValueError(
                "Invalid cache capacity"
            )

        self.storage = storage
        self.model_store = ModelStore(storage)
        self.max_cached_models = max_cached_models
        self.specifications = {}
        self.cache = {}
        self.lock = RLock()

    def register(self, specification, overwrite=False):

        if not isinstance(
            specification,
            ModelSpecification,
        ):

            specification = ModelSpecification.model_validate(
                specification
            )

        with self.lock:

            model_id = specification.model_id

            if model_id in self.specifications and not overwrite:

                raise ValueError(
                    f"Model already registered: {model_id}"
                )

            if not self.storage.verify(
                specification.relative_path,
                specification.sha256,
            ):

                raise ValueError(
                    f"Artifact verification failed: {model_id}"
                )

            self.specifications[model_id] = specification

            self.cache.pop(model_id, None)

        return specification

    def get(self, model_id):

        with self.lock:

            if model_id not in self.specifications:

                raise KeyError(
                    f"Unknown model: {model_id}"
                )

            return self.specifications[model_id]

    def list_models(self):

        with self.lock:

            return [
                specification.model_dump(mode="json")
                for specification in self.specifications.values()
            ]

    def save(self):

        self.storage.write_json(
            self.REGISTRY_PATH,
            {
                "schema_version": "1.0.0",
                "models": self.list_models(),
            },
        )

    def restore(self):

        document = self.storage.read_json(
            self.REGISTRY_PATH
        )

        if document["schema_version"] != "1.0.0":

            raise ValueError(
                "Unsupported registry schema"
            )

        with self.lock:

            restored = {}

            for item in document["models"]:

                specification = ModelSpecification.model_validate(
                    item
                )

                if specification.model_id in restored:

                    raise ValueError(
                        "Duplicate model identifier"
                    )

                if not self.storage.verify(
                    specification.relative_path,
                    specification.sha256,
                ):

                    raise ValueError(
                        "Artifact checksum mismatch"
                    )

                restored[
                    specification.model_id
                ] = specification

            self.specifications = restored

            self.cache.clear()

        gc.collect()

        return len(self.specifications)

    def load(self, model_id):

        with self.lock:

            specification = self.get(model_id)

            if model_id in self.cache:

                model = self.cache.pop(model_id)

                self.cache[model_id] = model

                return model

            model = self.model_store.load(
                specification.relative_path,
                specification.sha256,
            )

            if len(self.cache) >= self.max_cached_models:

                oldest = next(iter(self.cache))

                del self.cache[oldest]

            self.cache[model_id] = model

            return model

    def unload(self, model_id):

        with self.lock:

            self.cache.pop(model_id, None)

        gc.collect()

    def clear_cache(self):

        with self.lock:

            self.cache.clear()

        gc.collect()

    def verify_all(self):

        with self.lock:

            return {
                model_id: self.storage.verify(
                    specification.relative_path,
                    specification.sha256,
                )
                for model_id, specification
                in self.specifications.items()
            }
