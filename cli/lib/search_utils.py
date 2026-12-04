# expects to be located at [project root]/cli/lib/
# with data files locate at [project root]/data/
import json
import string as st
from pathlib import Path

from nltk.stem import PorterStemmer

HERE = Path(__file__).resolve()
ROOT = HERE.parent.parent.parent
TRANS_TABLE = str.maketrans('', '', st.punctuation)

def load_stopwords() -> set[str]:
    with open(ROOT / "data/stopwords.txt", mode="r") as f:
        stopwords = f.read().splitlines()
        return {s.lower().translate(TRANS_TABLE) for s in stopwords}

STOPWORDS = load_stopwords()

def load_movie_data() -> dict:
    with open(ROOT / "data/movies.json", "r") as f:
        data = json.load(f)
        return data

def tokenize_string(string: str) -> set[str]:
    # removes capitalization
    # removes punctuation
    # tokenizes string by whitespace
    tokens = string.lower().translate(TRANS_TABLE).split()
    no_stopwords = set(tokens) - STOPWORDS

    stemmer = PorterStemmer()
    tokenized_text = {stemmer.stem(token) for token in no_stopwords}
    return tokenized_text
