from this import s

from sentence_transformers import SentenceTransformer
import numpy as np
from .search_utils import *
from .constants import *
import os


class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)
        self.embeddings_path = os.path.join(CACHE_DIR, "movie_embeddings.npy")
        self.embeddings = None
        self.documents = None
        self.document_map: dict[int, Movie] = {}

    def generate_embedding(self, text:str):
        if not text.replace(" ", ""):
            raise ValueError("Empty string")
        return self.model.encode([text])[0]

    def build_embeddings(self, documents: list[Movie]):
        self.documents = documents
        movie_strings = [f"{doc['title']}: {doc['description']}" for doc in self.documents]

        for m in self.documents:
            self.document_map[m["id"]] = m

        self.embeddings = self.model.encode(movie_strings, show_progress_bar=True)
        np.save(self.embeddings_path, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents: list[Movie]):
        self.documents = documents
        for m in self.documents:
            self.document_map[m["id"]] = m

        if os.path.exists(self.embeddings_path):
            self.embeddings = np.load(self.embeddings_path)
            if len(self.embeddings) == len(self.documents):
                return self.embeddings
            else:
                return self.build_embeddings(documents)
        else:
            return self.build_embeddings(documents)

def verify_model():
    s_search = SemanticSearch()
    print(f"Model loaded: {s_search.model}")
    print(f"Max sequence length: {s_search.model.max_seq_length}")

def embed_text(text:str):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings():
    ss = SemanticSearch()
    movies = load_movie_data()
    embeddings = ss.load_or_create_embeddings(movies)
    print(f"Number of docs: {len(movies)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )
