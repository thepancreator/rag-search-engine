# expects to be located at [project root]/cli/lib/
# with data files locate at [project root]/data/
import json
from typing import TypedDict, Any
from .constants import *
from nltk.stem import PorterStemmer

def load_stopwords() -> set[str]:
    with open(STOPWORDS_PATH, mode="r") as f:
        stopwords = f.read().splitlines()
        return {s.lower().translate(TRANS_TABLE) for s in stopwords}

STOPWORDS = load_stopwords()

def load_movie_data() -> list[Movie]:
    with open(DATA_PATH, "r") as f:
        data = json.load(f)
        # print("Movie data loaded", flush=True)
        return data["movies"]

def tokenize_string(string: str) -> list[str]:
    # removes capitalization
    # removes punctuation
    # tokenizes string by whitespace
    tokens = string.lower().translate(TRANS_TABLE).split()
    no_stopwords = [token for token in tokens if token not in STOPWORDS]

    stemmer = PorterStemmer()
    tokenized_text = [stemmer.stem(token) for token in no_stopwords]
    return tokenized_text

def tokenize_single_term(term: str):
    tokenized = tokenize_string(term)
    if len(tokenized) > 1:
        raise Exception(f"Expected single-token term; '{term}' is not single token.")
    else:
        return tokenized.pop()
