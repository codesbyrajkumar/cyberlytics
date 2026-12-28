
import numpy as np
import pytest

from cyberlytics.nlp.retrieval import (
    HybridRetrievalEngine,
)

from cyberlytics.rag.engine import (
    ThreatIntelligenceRAG,
)


class SyntheticEncoder:

    def encode(self, texts, **kwargs):

        vectors = []

        for text in texts:

            text = text.lower()

            vector = np.array([
                float("network" in text),
                float("phishing" in text),
                float("update" in text),
            ], dtype=np.float32)

            norm = np.linalg.norm(vector)

            if norm == 0:
                vector[0] = 1
                norm = 1

            vectors.append(vector / norm)

        return np.array(vectors)


@pytest.fixture
def documents():

    return [
        {
            "document_id": "CVE-2025-1000",
            "document_type": "vulnerability",
            "title": "Network vulnerability",
            "text": "Network security requires monitoring.",
            "source_url": "https://example.org/1",
        },
        {
            "document_id": "T1566",
            "document_type": "attack_technique",
            "title": "Phishing",
            "text": "Phishing prevention requires awareness.",
            "source_url": "https://example.org/2",
        },
        {
            "document_id": "CVE-2025-1001",
            "document_type": "vulnerability",
            "title": "Software update",
            "text": "Software update management improves security.",
            "source_url": "https://example.org/3",
        },
    ]


@pytest.fixture
def engine(documents):

    encoder = SyntheticEncoder()

    embeddings = encoder.encode([
        item["text"]
        for item in documents
    ])

    return HybridRetrievalEngine(
        documents,
        embeddings,
        encoder,
    )


def test_index_count(engine):

    assert engine.index.ntotal == 3


def test_embedding_dimension(engine):

    assert engine.dimension == 3


def test_semantic_search(engine):

    result = engine.semantic_search("phishing")

    assert result[0][0] == 1


def test_keyword_search(engine):

    result = engine.keyword_search("phishing")

    assert result[0][0] == 1


def test_hybrid_search(engine):

    result = engine.search("phishing")

    assert result[0]["document_id"] == "T1566"


def test_exact_identifier(engine):

    result = engine.search("CVE-2025-1001")

    assert result[0]["document_id"] == "CVE-2025-1001"

    assert result[0]["exact_identifier_match"]


def test_identifier_case(engine):

    result = engine.search("t1566")

    assert result[0]["document_id"] == "T1566"


def test_result_limit(engine):

    assert len(engine.search("security", limit=1)) == 1


def test_empty_query(engine):

    with pytest.raises(ValueError):
        engine.search("")


def test_invalid_limit(engine):

    with pytest.raises(ValueError):
        engine.search("security", limit=0)


def test_query_length(engine):

    with pytest.raises(ValueError):
        engine.search("a" * 1001)


def test_document_count_mismatch(documents):

    with pytest.raises(ValueError):

        HybridRetrievalEngine(
            documents,
            np.eye(2),
            SyntheticEncoder(),
        )


def test_nonfinite_embeddings(documents):

    embeddings = np.eye(3)

    embeddings[0, 0] = np.nan

    with pytest.raises(ValueError):

        HybridRetrievalEngine(
            documents,
            embeddings,
            SyntheticEncoder(),
        )


def test_duplicate_documents(documents):

    documents[1]["document_id"] = (
        documents[0]["document_id"]
    )

    with pytest.raises(ValueError):

        HybridRetrievalEngine(
            documents,
            np.eye(3),
            SyntheticEncoder(),
        )


def test_unnormalized_embeddings(documents):

    with pytest.raises(ValueError):

        HybridRetrievalEngine(
            documents,
            np.eye(3) * 2,
            SyntheticEncoder(),
        )


def test_unique_results(engine):

    results = engine.search("security")

    identifiers = [
        item["document_id"]
        for item in results
    ]

    assert len(identifiers) == len(set(identifiers))


def test_rag_answer(engine):

    rag = ThreatIntelligenceRAG(engine)

    result = rag.answer("phishing")

    assert result["grounded"]
    assert result["evidence"]


def test_rag_citations(engine):

    rag = ThreatIntelligenceRAG(engine)

    result = rag.answer("phishing")

    assert result["evidence"][0]["source_url"]


def test_rag_extractive(engine):

    rag = ThreatIntelligenceRAG(engine)

    result = rag.answer("network security")

    assert result["answer_type"] == "extractive"

    assert not result["generative_model_used"]


def test_rag_insufficient_evidence(engine):

    rag = ThreatIntelligenceRAG(engine)

    result = rag.answer("zzzzunknownword")

    assert not result["grounded"]
    assert result["evidence"] == []


def test_rag_empty_question(engine):

    with pytest.raises(ValueError):

        ThreatIntelligenceRAG(engine).answer("")


def test_rag_source_grounding(engine):

    rag = ThreatIntelligenceRAG(engine)

    result = rag.answer("network security")

    source_documents = {
        item["document_id"]: item["text"]
        for item in engine.documents
    }

    for evidence in result["evidence"]:

        assert evidence["passage"] in source_documents[
            evidence["document_id"]
        ]


def test_rag_evidence_limit(engine):

    result = ThreatIntelligenceRAG(
        engine
    ).answer("security")

    assert len(result["evidence"]) <= 5


def test_rag_exact_identifier(engine):

    result = ThreatIntelligenceRAG(
        engine
    ).answer("CVE-2025-1001")

    assert result["evidence"][0][
        "document_id"
    ] == "CVE-2025-1001"


def test_rag_no_generated_claims(engine):

    result = ThreatIntelligenceRAG(
        engine
    ).answer("phishing")

    for evidence in result["evidence"]:

        assert evidence["passage"] in result["answer"]
