from lib.search_utils import *
import string

def keyword_search(keyword: str) -> list:
    keywords = tokenize_string(keyword)
    stopwords = load_stopwords()
    keywords = keywords - stopwords
    data = load_movie_data()
    results = []
    for item in data["movies"]:
        title_tokens = tokenize_string(item["title"])
        title_tokens = title_tokens - stopwords
        if any(key in token for key in keywords for token in title_tokens):
            results.append(item)

    return results
