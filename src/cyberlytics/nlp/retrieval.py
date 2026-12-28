
import re
import numpy as np
import faiss

from sklearn.feature_extraction.text import TfidfVectorizer


class HybridRetrievalEngine:

    def __init__(
        self,
        documents,
        embeddings,
        encoder,
        keyword_vectorizer=None,
        keyword_matrix=None,
        index=None,
    ):

        self.documents = documents
        self.encoder = encoder

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise ValueError("Invalid embeddings")

        if len(documents) != len(embeddings):
            raise ValueError("Document count mismatch")

        if not len(documents):
            raise ValueError("Empty corpus")

        if not np.isfinite(embeddings).all():
            raise ValueError("Nonfinite embeddings")

        if not np.allclose(
            np.linalg.norm(embeddings, axis=1),
            1,
            atol=1e-4,
        ):
            raise ValueError("Embeddings must be normalized")

        self.dimension = embeddings.shape[1]

        self.identifiers = {
            item["document_id"].upper(): position
            for position, item in enumerate(documents)
        }

        if len(self.identifiers) != len(documents):
            raise ValueError("Duplicate document identifiers")

        if index is None:

            self.index = faiss.IndexFlatIP(
                self.dimension
            )

            self.index.add(embeddings)

        else:

            if index.ntotal != len(documents):
                raise ValueError("Index count mismatch")

            if index.d != self.dimension:
                raise ValueError("Index dimension mismatch")

            self.index = index

        if keyword_vectorizer is None:

            self.vectorizer = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=100000,
                sublinear_tf=True,
                dtype=np.float32,
            )

            self.keyword_matrix = (
                self.vectorizer.fit_transform([
                    item["text"]
                    for item in documents
                ])
            )

        else:

            self.vectorizer = keyword_vectorizer
            self.keyword_matrix = keyword_matrix

            if keyword_matrix.shape[0] != len(documents):
                raise ValueError("Keyword matrix mismatch")

    def validate_query(self, query, limit):

        query = str(query).strip()

        if not query or len(query) > 1000:
            raise ValueError("Invalid query")

        if not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("Invalid result limit")

        return query

    def semantic_search(self, query, limit=10):

        query = self.validate_query(query, limit)

        vector = self.encoder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        vector = np.ascontiguousarray(
            vector,
            dtype=np.float32,
        )

        if vector.shape != (1, self.dimension):
            raise ValueError("Query embedding mismatch")

        if not np.isfinite(vector).all():
            raise ValueError("Invalid query embedding")

        scores, indices = self.index.search(
            vector,
            min(limit, len(self.documents)),
        )

        return [
            (int(position), float(score))
            for position, score in zip(
                indices[0],
                scores[0],
            )
            if position >= 0
        ]

    def keyword_search(self, query, limit=10):

        query = self.validate_query(query, limit)

        vector = self.vectorizer.transform(
            [query]
        )

        scores = (
            self.keyword_matrix @ vector.T
        ).toarray().ravel()

        positions = np.argsort(
            -scores,
            kind="stable",
        )[:limit]

        return [
            (int(position), float(scores[position]))
            for position in positions
            if scores[position] > 0
        ]

    def search(self, query, limit=5):

        query = self.validate_query(query, limit)

        candidate_limit = min(
            max(limit * 4, 20),
            100,
        )

        semantic = self.semantic_search(
            query,
            candidate_limit,
        )

        keyword = self.keyword_search(
            query,
            candidate_limit,
        )

        fused = {}

        for ranking in [semantic, keyword]:

            for rank, (position, _) in enumerate(
                ranking,
                start=1,
            ):

                fused[position] = (
                    fused.get(position, 0)
                    + 1 / (60 + rank)
                )

        identifiers = re.findall(
            r"\bCVE-\d{4}-\d{4,}\b|\bT\d{4}(?:\.\d{3})?\b",
            query.upper(),
        )

        exact_positions = []

        for identifier in identifiers:

            if identifier in self.identifiers:

                position = self.identifiers[identifier]

                if position not in exact_positions:
                    exact_positions.append(position)

        ranked = sorted(
            fused,
            key=lambda position: (
                -fused[position],
                position,
            ),
        )

        ordered = exact_positions + [
            position
            for position in ranked
            if position not in exact_positions
        ]

        semantic_scores = dict(semantic)
        keyword_scores = dict(keyword)

        return [
            {
                **self.documents[position],
                "rank": rank,
                "retrieval_score": float(
                    fused.get(position, 0)
                ),
                "semantic_similarity": semantic_scores.get(
                    position
                ),
                "keyword_similarity": keyword_scores.get(
                    position
                ),
                "exact_identifier_match": (
                    position in exact_positions
                ),
            }
            for rank, position in enumerate(
                ordered[:limit],
                start=1,
            )
        ]
