import os
from typing import Any

from .constants import *
from .keyword_search import InvertedIndex
from .search_utils import *
from .semantic_search import ChunkedSemanticSearch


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

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[RRFSearchResult]:
        bm25_results = self._bm25_search(query, limit*500)
        bm25_idx_rankings = {item["id"]:rank for rank, item in enumerate(bm25_results)}

        semantic_results = self.semantic_search.search_chunks(query, limit*500)
        semantic_idx_rankings = {item["id"]:rank for rank, item in enumerate(semantic_results)}

        rrf_scores: list[RRFSearchResult] = []
        for doc in self.semantic_search.doc_map:
            id = doc
            bm25_rrf_score = rrf_score(bm25_idx_rankings[id], k) if id in bm25_idx_rankings else 0.0
            semantic_rrf_score = rrf_score(semantic_idx_rankings[id], k) if id in semantic_idx_rankings else 0.0
            rrf_scores.append({
                "id": id,
                "document": self.semantic_search.doc_map[id],
                "bm25_rank": bm25_idx_rankings.get(id, 0),
                "bm25_rrf_score": bm25_rrf_score,
                "semantic_rank": semantic_idx_rankings.get(id, 0),
                "semantic_rrf_score": semantic_rrf_score,
                "total_rrf_score": bm25_rrf_score + semantic_rrf_score
            })

        def _sort_on(item: RRFSearchResult):
            return item["total_rrf_score"]

        return sorted(rrf_scores, key=_sort_on, reverse=True)[:limit]


def normalize(scores: list[float]) -> list[float]:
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

def rrf_score(rank: int, k:int = 60) -> float:
    return 1 / (k + rank)

def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score

def weighted_search(query: str, alpha: float = 0.5, limit: int = DEFAULT_SEARCH_LIMIT) -> None:
    hybrid = HybridSearch(load_movie_data())
    results = hybrid.weighted_search(query, alpha, limit)
    for i, result in enumerate(results):
        print(f"{i+1}. {result["title"]}")
        print(f"\tHybrid Score: {result["hybrid_score"]:.3f}")
        print(f"\tBM25: {result['keyword_score']:.3f}, Semantic: {result['semantic_score']:.3f}")
        print(f"\t{result['document'][:100]}...")

def rrf_search(query: str, k: int, limit: int = DEFAULT_SEARCH_LIMIT) -> None:
    hybrid = HybridSearch(load_movie_data())
    results = hybrid.rrf_search(query, k, limit)
    for i, result in enumerate(results):
        print(f"{i + 1}. {result['document']['title']}")
        print(f"  RRF Score: {result['total_rrf_score']:.3f}")
        print(f"  BM25 Rank: {result['bm25_rank']}, Semantic Rank: {result['semantic_rank']}")
        print(f"  {result['document']['description'][:100]}...\n")
