import argparse
import pickle as pl
from typing import Any

from lib.hybrid_search import *
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam



def main() -> None:
    llm_queries = {}
    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key

    )
    model = "openrouter/free"

    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize scores")
    _ = normalize_parser.add_argument("scores", nargs="*", help="Scores to normalize")

    weighted_search_parser = subparsers.add_parser(name="weighted-search")
    weighted_search_parser.add_argument("query", type=str, help="Search query")
    weighted_search_parser.add_argument("--alpha", type=float, default=0.5, help="Semantic to keyword ratio")
    weighted_search_parser.add_argument("--limit", type=int, default=5, help="Search result return limit")

    rrf_search_parser = subparsers.add_parser(name="rrf-search")
    rrf_search_parser.add_argument("query", type=str, help="Search query")
    rrf_search_parser.add_argument("--k", type=int, default=60, help="Ranking weighting")
    rrf_search_parser.add_argument("--limit", type=int, default=5, help="Search result return limit")
    rrf_search_parser.add_argument("--enhance", type=str, choices=["spell"], help="Query enhancement method")
    args = parser.parse_args()

    match args.command:
        case "normalize":
            scores = [float(f) for f in args.scores]
            normalize(scores)
        case "weighted-search":
            scores = weighted_search(args.query, args.alpha, args.limit)
        case "rrf-search":
            if args.enhance == "spell":
                previous_queries: dict[str, str] = {}
                try:
                    with open(LLM_QUERY_PATH, "rb") as f:
                        previous_queries = pl.load(f)
                except FileNotFoundError:
                    pass

                messages: list[ChatCompletionMessageParam] = [
                    {
                        "role":"user",
                        "content": f"""Fix any spelling errors in the user-provided movie search query below.
                        Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
                        Preserve punctuation and capitalization unless a change is required for a typo fix.
                        If there are no spelling errors, or if you're unsure, output the original query unchanged.
                        Output only the final query text, nothing else.
                        User query: "{args.query}"
                        """
                    }
                ]
                if args.query in previous_queries:
                    query = previous_queries[args.query]
                    print(f"'{args.query}' submitted previously, loading cached LLM response: '{query}'")
                else:
                    print(f"'{args.query}' is new, saving LLM response to cache")
                    response = client.chat.completions.create(messages=messages, model=model)
                    query = response.choices[0].message.content
                    print(f"LLM response: '{query}'")
                    previous_queries[args.query] = query
                    with open(LLM_QUERY_PATH, "wb") as f:
                        pl.dump(previous_queries, f)

                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")
            else:
                query = args.query
            rrf_search(query, args.k, args.limit)

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
