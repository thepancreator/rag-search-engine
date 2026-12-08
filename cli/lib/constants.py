from pathlib import Path
import string as st
from typing import TypedDict

class Movie(TypedDict):
    id: int
    title: str
    description: str

HERE = Path(__file__).resolve()
ROOT = HERE.parent.parent.parent
TRANS_TABLE = str.maketrans('', '', st.punctuation)

BM25_K1 = 1.5
