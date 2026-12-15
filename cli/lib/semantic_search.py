import json
import os
import re
from _collections_abc import dict_items
from typing import Any, TypedDict

import numpy as np
from numpy import dtype, ndarray
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from .constants import *
from .search_utils import *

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

class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name: str = model_name
        self.model: SentenceTransformer = SentenceTransformer(self.model_name)
        self.embeddings: EmbeddingArray
        self.documents: list[Movie] = []
        self.document_map: dict[int, Movie] = {}

    def generate_embedding(self, text:str):
        if not text.replace(" ", ""):
            raise ValueError("Empty string")
        return self.model.encode([text])[0]

    def build_embeddings(self, documents: list[Movie]) -> EmbeddingArray:
        self.documents = documents
        for m in self.documents:
            self.document_map[m["id"]] = m

        movie_strings = [f"{doc['title']}: {doc['description']}" for doc in self.documents]
        # creates NumPy array with one row per input string (in a list[str] input), accessible with indices or enumerate()
        self.embeddings = self.model.encode(movie_strings, show_progress_bar=True)

        os.makedirs(os.path.dirname(MOVIE_EMBEDDINGS_PATH), exist_ok=True)
        np.save(MOVIE_EMBEDDINGS_PATH, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents: list[Movie]) -> EmbeddingArray:
        self.documents = documents
        for m in self.documents:
            self.document_map[m["id"]] = m

        if os.path.exists(MOVIE_EMBEDDINGS_PATH):
            self.embeddings = np.load(MOVIE_EMBEDDINGS_PATH)
            if len(self.embeddings) == len(self.documents):
                print("Embeddings file found, correct length")
                return self.embeddings
            else:
                print("Embeddings file exists, incorrect length. Re-making embeddings file now")
                return self.build_embeddings(documents)
        else:
            print("Embeddings file does not exist, creating now")
            return self.build_embeddings(documents)

    def search(self, query: str, limit: int) -> list[SearchResult]:
        if not len(self.embeddings):
            raise ValueError("No embeddings loaded. Call 'load_or_create_embeddings' first.")

        embed_query = self.generate_embedding(query)
        cosine_similarities = [
            (cosine_similarity(embed_query, embedding), self.documents[index]) for index, embedding in enumerate(self.embeddings)
        ]

        def _sort_on(item: tuple[float, Movie]) -> float:
            return item[0]

        sorted_similarites = sorted(cosine_similarities, key=_sort_on, reverse=True)

        search_results: list[SearchResult] = []
        for item in sorted_similarites[:limit]:
            search_results.append({
                "score":item[0],
                "title":item[1]["title"],
                "description":item[1]["description"]
            })
        return search_results

class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings: EmbeddingArray
        self.chunk_metadata: list[ChunkMetadata] = []

    def build_chunk_embeddings(self, documents: list[Movie]) -> EmbeddingArray:
        self.documents = documents
        for m in self.documents:
            self.document_map[m["id"]] = m

        all_chunks: list[str] = []
        metadata: list[ChunkMetadata] = []

        for movie_idx, doc in enumerate(self.documents):
            if not doc["description"].strip():
                continue
            chunks = semantic_text_chunking(doc["description"], 4, 1)
            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                metadata.append({
                    "movie_idx": movie_idx,
                    "chunk_idx": chunk_idx,
                    "total_chunks": len(chunks)
                })

        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        os.makedirs(os.path.dirname(CHUNK_EMBEDDINGS_PATH), exist_ok=True)
        np.save(CHUNK_EMBEDDINGS_PATH, self.chunk_embeddings)

        self.chunk_metadata = metadata
        with open(CHUNK_METADATA_PATH, "w") as f:
            json.dump({
                "chunks": self.chunk_metadata,
                "total_chunks": len(all_chunks)
            }, f, indent=2)
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[Movie]) -> EmbeddingArray:
        self.documents = documents
        for m in self.documents:
            self.document_map[m["id"]] = m

        if os.path.exists(CHUNK_EMBEDDINGS_PATH) and os.path.exists(CHUNK_METADATA_PATH):
            print("Chunk embeddings and metadata found, loading now")
            self.chunk_embeddings = np.load(CHUNK_EMBEDDINGS_PATH)
            with open(CHUNK_METADATA_PATH, 'r') as f:
                data = json.load(f)
                self.chunk_metadata = data["chunks"]
            return self.chunk_embeddings
        else:
            print("Chunk embeddings not found, creating now")
            return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10) -> list[ChunkSearchResult]:
        query_embedding = self.generate_embedding(query)
        chunk_scores: list[ChunkSearchScore] = []
        for chunk_embedding, metadata in zip(self.chunk_embeddings, self.chunk_metadata):
            score = cosine_similarity(query_embedding, chunk_embedding)
            chunk_scores.append({
                "chunk_idx": metadata["chunk_idx"],
                "movie_idx": metadata["movie_idx"],
                "score": score
            })

        best_scores: dict[int, float] = {}
        for score in chunk_scores:
            movie_idx = score["movie_idx"]
            if movie_idx not in best_scores or score["score"] > best_scores[movie_idx]:
                best_scores[movie_idx] = score["score"]
        scores_tuples: list[tuple[int, float]] = list(best_scores.items())
        def _sort_on(item: tuple[int, float]):
            return item[1]
        sorted_scores: list[tuple[int, float]] = sorted(scores_tuples, key=_sort_on, reverse=True)
        top_scores: list[tuple[int, float]] = sorted_scores[:limit]
        results: list[ChunkSearchResult] = []
        for result in top_scores:
            movie = self.documents[result[0]]
            score = result[1]
            results.append({
                "id": movie["id"],
                "title": movie["title"],
                "document": movie["description"][:100],
                "score": round(score, 3)
            })

        return results

def verify_model() -> None:
    s_search = SemanticSearch()
    print(f"Model loaded: {s_search.model}")
    print(f"Max sequence length: {s_search.model.max_seq_length}")

def embed_text(text:str) -> None:
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings() -> None:
    ss = SemanticSearch()
    movies = load_movie_data()
    embeddings = ss.load_or_create_embeddings(movies)
    print(f"Number of docs: {len(movies)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )

def semantic_search(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> None:
    ss = SemanticSearch()
    movies: list[Movie] = load_movie_data()
    _ = ss.load_or_create_embeddings(movies)
    results = ss.search(query, limit)
    for index, result in enumerate(results, start=1):
        print(f"{index}. {result['title']} (score: {result['score']:.4f})")
        print(f"{result['description']:.100}...")
        print("\n")

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

def fixed_size_chunking(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = 0) -> list[str]:
    words = text.split()
    chunks: list[str] = []

    num_words = len(words)
    i = 0
    while i + overlap < num_words:
        chunks.append(" ".join(words[i:i + chunk_size]))
        i = i + chunk_size - overlap

    return chunks

def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = 0) -> None:
    chunks: list[str] = fixed_size_chunking(text, chunk_size, overlap)
    print(f"Chunking {len(text)} characters")

    for i, chunk in enumerate(chunks):
        print(f"{i + 1}. {chunk}")

def semantic_text_chunking(text: str, chunk_size: int = DEFAULT_SEMANTIC_CHUNK_SIZE, overlap: int = 0) -> list[str]:
    text = text.strip()
    if not text:
        return []
    phrases: list[str] = re.split(r"(?<=[.!?])\s+", text)
    semantic_chunks: list[str] = []

    num_phrases = len(phrases)
    if num_phrases == 1 and not phrases[0].endswith((".", "!", "?")):
        return [phrases[0]]
    i = 0
    while i + overlap < num_phrases:
        chunk = " ".join(phrases[i:i + chunk_size])
        stripped_chunk = chunk.strip()
        if stripped_chunk:
            semantic_chunks.append(stripped_chunk)
        i = i + chunk_size - overlap

    return semantic_chunks

def semantic_chunk_text(text: str, chunk_size: int = DEFAULT_SEMANTIC_CHUNK_SIZE, overlap: int = 0) -> None:
    semantic_chunks = semantic_text_chunking(text, chunk_size, overlap)
    print(f"Semantically chunking {len(text)} characters")

    for i, chunk in enumerate(semantic_chunks):
        print(f"{i + 1}. {chunk}")

def embed_chunks() -> None:
    css = ChunkedSemanticSearch()
    movies = load_movie_data()
    embeddings = css.load_or_create_chunk_embeddings(movies)
    print(f"Generated {len(embeddings)} chunked embeddings")

def search_chunked(query: str, limit: int = 5) -> None:
    css = ChunkedSemanticSearch()
    movies = load_movie_data()
    embeddings = css.load_or_create_chunk_embeddings(movies)
    results = css.search_chunks(query, limit)
    for i, result in enumerate(results):
        print(f"\n{i + 1}. {result["title"]} (score: {result["score"]:.4f})")
        print(f"    {result["document"]}")
