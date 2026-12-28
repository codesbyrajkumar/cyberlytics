
import hashlib
import json
import threading

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def verified_path(storage_root, artifact):

    root = Path(storage_root).resolve()

    path = (
        root / artifact["relative_path"]
    ).resolve()

    if not path.is_relative_to(root):
        raise ValueError("Invalid artifact location")

    with path.open("rb") as file:

        checksum = hashlib.file_digest(
            file, "sha256"
        ).hexdigest()

    if checksum != artifact["sha256"]:
        raise ValueError("Artifact checksum mismatch")

    return path


class AnomalyService:

    def __init__(self, storage_root):

        self.storage_root = Path(storage_root)
        self.lock = threading.RLock()

        registry = json.loads(
            (
                self.storage_root
                / "manifests/models/anomaly_registry.json"
            ).read_text()
        )

        self.specification = next(
            item for item in registry["models"]
            if item["model_id"] == "network_anomaly"
        )

        self.columns = self.specification["input_features"]

        self.preprocessor = joblib.load(
            verified_path(
                self.storage_root,
                self.specification["preprocessor"],
            )
        )

        self.detector = joblib.load(
            verified_path(
                self.storage_root,
                self.specification["artifact"],
            )
        )

    def predict(self, features):

        if not isinstance(features, pd.DataFrame):
            raise ValueError("Named network features required")

        if set(features.columns) != set(self.columns):
            raise ValueError("Anomaly feature schema mismatch")

        if not 1 <= len(features) <= 16:
            raise ValueError("Invalid batch size")

        with self.lock:

            transformed = self.preprocessor.transform(
                features[self.columns]
            )

            predictions, scores = self.detector.predict(
                transformed
            )

        predictions = np.asarray(predictions).reshape(-1)
        scores = np.asarray(scores).reshape(-1)

        if (
            len(predictions) != len(features)
            or len(scores) != len(features)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Invalid anomaly output")

        return {
            "model_id": "network_anomaly",
            "model_name": self.specification["model_name"],
            "score_type": self.specification["score_type"],
            "calibrated_probability": False,
            "research_only": True,
            "license_verified": self.specification["license_verified"],
            "commercial_use": self.specification["commercial_use"],
            "predictions": [
                {
                    "label": int(label),
                    "anomaly_score": float(score),
                }
                for label, score in zip(predictions, scores)
            ],
        }




class ResearchService:

    def __init__(self, storage_root):

        import faiss

        from scipy.sparse import load_npz
        from sentence_transformers import SentenceTransformer

        from cyberlytics.nlp.retrieval import HybridRetrievalEngine
        from cyberlytics.rag.engine import ThreatIntelligenceRAG

        root = Path(storage_root)

        pointer = json.loads(
            (root / "restore_points/phase08_latest.json").read_text()
        )

        artifacts = pointer["nlp_artifacts"]

        paths = {
            name: verified_path(root, item)
            for name, item in artifacts.items()
        }

        for item in pointer["embedding_model_manifest"]["files"]:
            verified_path(root, item)

        payload = json.loads(
            paths["corpus"].read_text()
        )

        if isinstance(payload, dict):

            documents = payload["documents"]

        else:

            documents = payload

        embeddings = np.load(
            paths["embeddings"],
            mmap_mode="r",
            allow_pickle=False,
        )

        if len(documents) != embeddings.shape[0]:
            raise ValueError("Corpus and embedding count mismatch")

        encoder = SentenceTransformer(
            str(root / "artifacts/nlp/minilm"),
            device="cpu",
            local_files_only=True,
        )

        vectorizer = joblib.load(
            paths["keyword_vectorizer"]
        )

        matrix = load_npz(paths["keyword_matrix"])

        index = faiss.read_index(
            str(paths["faiss_index"])
        )

        if index.ntotal != len(documents):
            raise ValueError("FAISS index count mismatch")

        self.retrieval = HybridRetrievalEngine(
            documents=documents,
            embeddings=embeddings,
            encoder=encoder,
            keyword_vectorizer=vectorizer,
            keyword_matrix=matrix,
            index=index,
        )

        self.rag = ThreatIntelligenceRAG(self.retrieval)

        self.lock = threading.RLock()

        self.document_count = len(documents)

    def search(self, query, limit=5):

        with self.lock:

            return self.retrieval.search(
                query,
                limit=limit,
            )

    def answer(self, question, top_k=5):

        with self.lock:

            return self.rag.answer(
                question,
                top_k=top_k,
            )

