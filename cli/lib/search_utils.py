import json
from pathlib import Path

def load_data() -> dict:
    here = Path(__file__).resolve()
    root = here.parent.parent.parent
    with open(root / "data/movies.json", "r") as f:
        data = json.load(f)
        return data

if __name__ == "__main__":
    load_data()
