import json
from pathlib import Path
import string as st

def load_data() -> dict:
    here = Path(__file__).resolve()
    root = here.parent.parent.parent
    with open(root / "data/movies.json", "r") as f:
        data = json.load(f)
        return data

def tokenize_string(string: str) -> set[str]:
    # removes capitalization
    string = string.lower()

    # removes punctuation
    trans_table = str.maketrans('', '', st.punctuation)
    string = string.translate(trans_table)

    # tokenizes string by whitespace
    tokens = string.split()

    return set(tokens)

if __name__ == "__main__":
    load_data()
