from .search_utils import *
from .constants import *
import pickle as pl
import sys
from collections import Counter
import math

def keyword_search(keyword: str) -> list:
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

    def __add_document(self, doc_id: int, text: str) -> None:
        tokenized = tokenize_string(text)
        if doc_id not in self.term_frequencies:
            self.term_frequencies[doc_id] = Counter()
        self.term_frequencies[doc_id].update(tokenized)

        for token in tokenized:
            if token not in self.index:
                self.index[token] = {doc_id}
            else:
                self.index[token].add(doc_id)

    def get_documents(self, term: str) -> list[int]:
        if term not in self.index:
            return []
        return sorted(self.index[term])

    def build(self):
        data = load_movie_data()
        for m in data:
            doc_id = m["id"]
            self.__add_document(doc_id, f"{m["title"]} {m["description"]}")
            self.docmap[doc_id] = m

    def save(self):
        with open(ROOT / "cache/index.pkl", "wb") as f:
            pl.dump(self.index, f)
        with open(ROOT / "cache/docmap.pkl", "wb") as f:
            pl.dump(self.docmap, f)
        with open(ROOT / "cache/term_frequencies.pkl", "wb") as f:
            pl.dump(self.term_frequencies, f)

    def load(self):
        try:
            with open(ROOT / "cache/index.pkl", "rb") as f:
                self.index = pl.load(f)
        except FileNotFoundError:
            print("Could not find index file at '[project root]/cache/index.pkl'")
            sys.exit(1)

        try:
            with open(ROOT / "cache/docmap.pkl", "rb") as f:
                self.docmap = pl.load(f)
        except FileNotFoundError:
            print("Could not find docmap file at '[project root]/cache/docmap.pkl'")
            sys.exit(1)

        try:
            with open(ROOT / "cache/term_frequencies.pkl", "rb") as f:
                self.term_frequencies = pl.load(f)
        except FileNotFoundError:
            print("Could not find term_frequencies file at '[project root]/cache/term_frequencies.pkl'")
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

    def get_bm25_tf(self, doc_id: int, term:str, k1=BM25_K1):
        tf = self.get_tf(doc_id, term)
        return (tf * (k1 + 1)) / (tf + k1)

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

def bm25_tf_command(doc_id: int, term:str, k1:float):
    idx = InvertedIndex()
    idx.load()
    term = tokenize_single_term(term)
    return idx.get_bm25_tf(doc_id, term, k1)
