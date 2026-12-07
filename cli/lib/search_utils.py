# expects to be located at [project root]/cli/lib/
# with data files locate at [project root]/data/
import json
import string as st
from pathlib import Path
from typing import TypedDict, Any

from nltk.stem import PorterStemmer

class Movie(TypedDict):
    id: int
    title: str
    description: str

HERE = Path(__file__).resolve()
ROOT = HERE.parent.parent.parent
TRANS_TABLE = str.maketrans('', '', st.punctuation)

def load_stopwords() -> set[str]:
    with open(ROOT / "data/stopwords.txt", mode="r") as f:
        stopwords = f.read().splitlines()
        return {s.lower().translate(TRANS_TABLE) for s in stopwords}

STOPWORDS = load_stopwords()

def load_movie_data() -> list[Movie]:
    with open(ROOT / "data/movies.json", "r") as f:
        data = json.load(f)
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
