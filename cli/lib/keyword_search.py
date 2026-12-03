from lib.search_utils import load_data
import string

def keyword_search(keyword: str) -> list:
    keyword = keyword.lower()

    trans_table = str.maketrans('', '', string.punctuation)
    # print(trans_table)
    keyword.translate(trans_table)

    data = load_data()
    results = []
    for item in data["movies"]:
        item_title = item["title"].lower()
        item_title = item_title.translate(trans_table)
        # print(item_title)

        if keyword in item_title:
            results.append(item)

    return results
