from lib.search_utils import load_data, tokenize_string
import string

def keyword_search(keyword: str) -> list:
    keywords = tokenize_string(keyword)
    data = load_data()
    results = []
    for item in data["movies"]:
        title_tokens = tokenize_string(item["title"])
        if any(key in token for key in keywords for token in title_tokens):
            results.append(item)


    return results
