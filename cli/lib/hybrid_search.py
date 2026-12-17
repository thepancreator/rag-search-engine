from typing import Any


import os

from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch
from .constants import *
from .search_utils import *


class HybridSearch:
    def __init__(self, documents: list[Movie]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query: str, limit: int) -> list[ChunkSearchResult]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query: str, alpha: float, limit: int = DEFAULT_SEARCH_LIMIT) -> list[HybridSearchResult]:
        bm25_results = self._bm25_search(query, limit*500)
        bm25_normalized = normalize([result["score"] for result in bm25_results])
        bm25_idx_normalized = {item["id"]:score for item, score in zip(bm25_results, bm25_normalized)}

        semantic_results = self.semantic_search.search_chunks(query, limit*500)
        semantic_normalized = normalize([result["score"] for result in semantic_results])
        semantic_idx_normalized = {item["id"]:score for item, score in zip(semantic_results, semantic_normalized)}
        hybrid_normalized_results: dict[int, HybridSearchResult] = {}
        for result in bm25_results:
            idx: int = result["id"]
            bm25: float = bm25_idx_normalized[idx]
            semantic = semantic_idx_normalized[idx]
            hybrid_normalized_results[idx] = {
                "title": result["title"],
                "document": result["document"],
                "keyword_score": bm25,
                "semantic_score": semantic,
                "hybrid_score": hybrid_score(bm25, semantic, alpha)
            }

        def _sort_on(item: tuple[int, HybridSearchResult]):
            return item[1]["hybrid_score"]
        sorted_hybrid = sorted(hybrid_normalized_results.items(), key=_sort_on, reverse=True)
        return [item[1] for item in sorted_hybrid][:limit]

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        raise NotImplementedError("RRF hybrid search is not implemented yet.")

def normalize(scores: list[float]):
    if not scores:
        return []
    min_score = min(scores)
    max_score = max(scores)
    normalized: list[float] = []
    if min_score == max_score:
        for _ in range(len(scores)):
            normalized.append(1.0)

        return normalized
    normalized = [((score - min_score)/(max_score - min_score)) for score in scores]
    return normalized

def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score

def weighted_search(query: str, alpha: float = 0.5, limit: int = DEFAULT_SEARCH_LIMIT):
    hybrid = HybridSearch(load_movie_data())
    results = hybrid.weighted_search(query, alpha, limit)
    for i, result in enumerate(results):
        print(f"{i+1}. {result["title"]}")
        print(f"\tHybrid Score: {result["hybrid_score"]:.3f}")
        print(f"\tBM25: {result['keyword_score']:.3f}, Semantic: {result['semantic_score']:.3f}")
        print(f"\t{result['document'][:100]}...")
