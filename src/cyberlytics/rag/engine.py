
import re

from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
)


class ThreatIntelligenceRAG:

    def __init__(self, retrieval_engine):

        self.retrieval = retrieval_engine

    def tokens(self, text):

        return {
            token
            for token in re.findall(
                r"[a-z0-9]+",
                text.lower(),
            )
            if token not in ENGLISH_STOP_WORDS
            and len(token) > 1
        }

    def passages(self, text):

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text,
        )

        passages = []

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            for start in range(
                0,
                len(sentence),
                800,
            ):

                passages.append(
                    sentence[start:start + 800]
                )

        return passages

    def answer(self, question, top_k=5):

        question = str(question).strip()

        if not question or len(question) > 1000:
            raise ValueError("Invalid question")

        results = self.retrieval.search(
            question,
            limit=top_k,
        )

        query_tokens = self.tokens(question)

        candidates = []

        for result in results:

            for passage in self.passages(
                result["text"]
            ):

                passage_tokens = self.tokens(
                    passage
                )

                overlap = len(
                    query_tokens & passage_tokens
                )

                relevance = (
                    overlap / max(
                        1,
                        len(query_tokens),
                    )
                )

                if (
                    overlap == 0
                    and not result["exact_identifier_match"]
                ):
                    continue

                candidates.append({
                    "document_id": result["document_id"],
                    "title": result["title"],
                    "passage": passage,
                    "source_url": result["source_url"],
                    "sources": result.get("sources", []),
                    "relevance": relevance,
                    "retrieval_rank": result["rank"],
                    "exact_identifier_match": result[
                        "exact_identifier_match"
                    ],
                })

        candidates.sort(
            key=lambda item: (
                -int(item["exact_identifier_match"]),
                -item["relevance"],
                item["retrieval_rank"],
            )
        )

        evidence = []
        seen = set()
        document_counts = {}

        for candidate in candidates:

            passage = candidate["passage"]

            identifier = candidate["document_id"]

            if passage in seen:
                continue

            if document_counts.get(identifier, 0) >= 2:
                continue

            seen.add(passage)

            document_counts[identifier] = (
                document_counts.get(identifier, 0) + 1
            )

            evidence.append(candidate)

            if len(evidence) >= 5:
                break

        if not evidence:

            return {
                "question": question,
                "answer": (
                    "Insufficient matching evidence "
                    "in the local intelligence corpus."
                ),
                "evidence": [],
                "answer_type": "extractive",
                "grounded": False,
                "generative_model_used": False,
            }

        answer = "\n\n".join(
            f"[{position}] {item['passage']}"
            for position, item in enumerate(
                evidence,
                start=1,
            )
        )

        return {
            "question": question,
            "answer": answer,
            "evidence": evidence,
            "answer_type": "extractive",
            "grounded": True,
            "generative_model_used": False,
        }
