from typing import Dict, List

from rank_bm25 import BM25Okapi


class BM25Reranker:
    def __init__(self) -> None:
        pass

    def rerank(self, query: str, docs: List[Dict], top_k: int = 5):
        if not docs:
            return []

        corpus = [d["event"].text for d in docs]
        tokenized_corpus = [doc.split() for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)

        tokenized_query = query.split()
        scores = bm25.get_scores(tokenized_query)

        # pair (score, event)
        ranked = sorted(
            zip(scores, [d["event"] for d in docs]), key=lambda x: x[0], reverse=True
        )

        # return events only (top_k)
        return [event for score, event in ranked[:top_k]]
