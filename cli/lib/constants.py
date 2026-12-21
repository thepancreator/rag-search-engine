import os
import string as st
from typing import TypedDict, Any

from numpy.typing import NDArray


class Movie(TypedDict):
    id: int
    title: str
    description: str

EmbeddingArray = NDArray[Any]

class SearchResult(TypedDict):
    score: float
    title: str
    description: str

class ChunkMetadata(TypedDict):
    movie_idx: int
    chunk_idx: int
    total_chunks: int

class ChunkSearchScore(TypedDict):
    chunk_idx: int
    movie_idx: int
    score: float

class ChunkSearchResult(TypedDict):
    id: int
    title: str
    document: str
    score: float

class HybridSearchResult(TypedDict):
    title: str
    document: str
    keyword_score: float
    semantic_score: float
    hybrid_score: float

class RRFSearchResult(TypedDict):
    id: int
    document: Movie
    bm25_rank: int
    bm25_rrf_score: float
    semantic_rank: int
    semantic_rrf_score: float
    total_rrf_score: float

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "movies.json")
STOPWORDS_PATH = os.path.join(ROOT, "data", "stopwords.txt")
CACHE_DIR = os.path.join(ROOT, "cache")
MOVIE_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, "movie_embeddings.npy")
CHUNK_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, "chunk_embeddings.npy")
CHUNK_METADATA_PATH = os.path.join(CACHE_DIR, "chunk_metadata.json")
LLM_SPELL_QUERY_PATH = os.path.join(CACHE_DIR, "llm_spell_queries.pkl")
LLM_REWRITE_QUERY_PATH = os.path.join(CACHE_DIR, "llm_rewrite_queries.pkl")
LLM_EXPAND_QUERY_PATH = os.path.join(CACHE_DIR, "llm_expand_queries.pkl")

TRANS_TABLE: dict[int, int | None] = str.maketrans('', '', st.punctuation)

BM25_K1 = 1.5
BM25_B = 0.75
DEFAULT_SEARCH_LIMIT = 5
DEFAULT_CHUNK_SIZE = 200
DEFAULT_SEMANTIC_CHUNK_SIZE = 4
