# to-do: standardize search result TypedDict format

import math
import pickle as pl
import sys
from collections import Counter
from statistics import mean
from typing import Any

from .constants import *
from .search_utils import *

def keyword_search(keyword: str) -> list[Movie]:
    keywords = tokenize_string(keyword)
    # data = load_movie_data()
    match_ids = []
    idx = InvertedIndex()
    idx.load()
    for key in keywords:
        match_ids.extend(idx.get_documents(key))

    # for item in data:
    #     title_tokens = tokenize_string(item["title"])
    #     if any(key in token for key in keywords for token in title_tokens):
    #         results.append(item)
    results = [idx.docmap[i] for i in sorted(match_ids)]

    return results

class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = {}
        self.docmap: dict[int, Movie] = {}
        self.term_frequencies: dict[int, Counter] = {}
        self.doc_lengths: dict[int, int] = {}
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.tf_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")

    def __add_document(self, doc_id: int, text: str) -> None:
        tokenized = tokenize_string(text)
        self.doc_lengths[doc_id] = len(tokenized)

        if doc_id not in self.term_frequencies:
            self.term_frequencies[doc_id] = Counter()
        self.term_frequencies[doc_id].update(tokenized)

        for token in tokenized:
            if token not in self.index:
                self.index[token] = {doc_id}
            else:
                self.index[token].add(doc_id)

    def __get_avg_doc_length(self):
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def get_documents(self, term: str) -> list[int]:
        if term not in self.index:
            return []
        return sorted(self.index[term])

    def build(self):
        data = load_movie_data()
        # print("Building movie data docmap", flush=True)
        for m in data:
            doc_id = m["id"]
            self.__add_document(doc_id, f"{m["title"]} {m["description"]}")
            self.docmap[doc_id] = m

    def save(self):
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pl.dump(self.index, f)
        with open(self.docmap_path, "wb") as f:
            pl.dump(self.docmap, f)
        with open(self.tf_path, "wb") as f:
            pl.dump(self.term_frequencies, f)
        with open(self.doc_lengths_path, "wb") as f:
            pl.dump(self.doc_lengths, f)

    def load(self):
        try:
            with open(self.index_path, "rb") as f:
                self.index = pl.load(f)
        except FileNotFoundError:
            print(f"Could not find index file at '{self.index_path}'")
            sys.exit(1)
        try:
            with open(self.docmap_path, "rb") as f:
                self.docmap = pl.load(f)
        except FileNotFoundError:
            print(f"Could not find docmap file at '{self.docmap_path}'")
            sys.exit(1)
        try:
            with open(self.tf_path, "rb") as f:
                self.term_frequencies = pl.load(f)
        except FileNotFoundError:
            print(f"Could not find term_frequencies file at '{self.tf_path}'")
            sys.exit(1)
        try:
            with open(self.doc_lengths_path, "rb") as f:
                self.doc_lengths = pl.load(f)
        except FileNotFoundError:
            print(f"Could not find doc_lengths file at '{self.doc_lengths_path}'")
            sys.exit(1)

    def get_tf(self, doc_id: int, term: str) -> int:
        if term in self.term_frequencies[doc_id]:
            return self.term_frequencies[doc_id][term]
        else:
            return 0

    def get_idf(self, term:str):
        if term not in self.index:
            return 0.0
        N = len(self.docmap)
        df = len(self.index[term])

        # print(f"Doc count: {total_doc_count}")
        # print(f"Matching doc count :{total_doc_term_match}")
        return math.log((N + 1) / (df + 1))

    def get_bm25_idf(self, term:str):
        N = len(self.docmap)
        df = len(self.index[term])
        return math.log((N - df + 0.5) / (df + 0.5) + 1)

    def get_bm25_tf(self, doc_id: int, term:str, k1=BM25_K1, b=BM25_B):
        length_norm = 1 - b + b * (self.doc_lengths[doc_id] / self.__get_avg_doc_length())
        tf = self.get_tf(doc_id, term)
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def bm25(self, doc_id: int, term: str):
        bm25_tf = self.get_bm25_tf(doc_id, term)
        bm25_idf = self.get_bm25_idf(term)
        return bm25_tf * bm25_idf

    def bm25_search(self, query: str, limit: int) -> list[ChunkSearchResult]:
        tq = tokenize_string(query)
        scores: dict[int, tuple[str, float]] = {}
        for doc_id in self.docmap:
            scores[doc_id] = (self.docmap[doc_id]["title"], sum([self.bm25(doc_id, term) for term in tq]))

        def _sort_on(score: tuple[int, tuple[str, float]]):
            return score[1][1]

        score_tups = [(doc_id, title_score) for doc_id, title_score in scores.items()]
        sorted_scores = sorted(score_tups, key=_sort_on, reverse=True)
        results = []
        for result in sorted_scores[:limit]:
            results.append({
                "id": result[0],
                "title": result[1][0],
                "score": result[1][1],
                "document": self.docmap[result[0]]["description"][:100]
            })

        return results


def build_command():
    inverted_index = InvertedIndex()
    inverted_index.build()
    inverted_index.save()
    return inverted_index

def tf_command(doc_id: int, term: str):
    idx = InvertedIndex()
    idx.load()
    term = tokenize_single_term(term)
    return idx.get_tf(doc_id, term)

def idf_command(term:str):
    idx = InvertedIndex()
    idx.load()
    term = tokenize_single_term(term)
    return idx.get_idf(term)

def bm25_idf_command(term: str):
    idx = InvertedIndex()
    idx.load()
    term = tokenize_single_term(term)
    return idx.get_bm25_idf(term)

def bm25_tf_command(doc_id: int, term:str, k1:float, b:float):
    idx = InvertedIndex()
    idx.load()
    term = tokenize_single_term(term)
    return idx.get_bm25_tf(doc_id, term, k1, b)

def bm25_search_command(query: str, limit: int):
    idx = InvertedIndex()
    idx.load()
    return idx.bm25_search(query, limit)
