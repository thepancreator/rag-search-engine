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
    rrf_search_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Query enhancement method")
    args = parser.parse_args()

    match args.command:
        case "normalize":
            scores = [float(f) for f in args.scores]
            normalize(scores)
        case "weighted-search":
            scores = weighted_search(args.query, args.alpha, args.limit)
        case "rrf-search":
            match args.enhance:
                case "spell":
                    previous_spell_queries: dict[str, str] = {}
                    try:
                        with open(LLM_SPELL_QUERY_PATH, "rb") as f:
                            previous_spell_queries = pl.load(f)
                    except FileNotFoundError:
                        pass

                    spell_message: list[ChatCompletionMessageParam] = [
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
                    if args.query in previous_spell_queries:
                        query = previous_spell_queries[args.query]
                        print(f"'{args.query}' submitted previously, loading cached LLM response: '{query}'")
                    else:
                        print(f"'{args.query}' is new, saving LLM response to cache")
                        spell_response = client.chat.completions.create(messages=spell_message, model=model)
                        query = spell_response.choices[0].message.content
                        previous_spell_queries[args.query] = query
                        with open(LLM_SPELL_QUERY_PATH, "wb") as f:
                            pl.dump(previous_spell_queries, f)

                case "rewrite":
                    previous_rewrite_queries: dict[str, str] = {}
                    try:
                        with open(LLM_REWRITE_QUERY_PATH, "rb") as f:
                            previous_rewrite_queries = pl.load(f)
                    except FileNotFoundError:
                        pass

                    rewrite_message: list[ChatCompletionMessageParam] = [
                        {
                            "role": "user",
                            "content": f"""Rewrite the user-provided movie search query below to be more specific and searchable.

                            Consider:
                            - Common movie knowledge (famous actors, popular films)
                            - Genre conventions (horror = scary, animation = cartoon)
                            - Keep the rewritten query concise (under 10 words)
                            - It should be a Google-style search query, specific enough to yield relevant results
                            - Don't use boolean logic

                            Examples:
                            - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
                            - "movie about bear in london with marmalade" -> "Paddington London marmalade"
                            - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

                            If you cannot improve the query, output the original unchanged.
                            Output only the rewritten query text, nothing else.

                            User query: "{args.query}"
                            """
                        }
                    ]
                    if args.query in previous_rewrite_queries:
                        query = previous_rewrite_queries[args.query]
                        print(f"'{args.query}' submitted previously, loading cached LLM response: '{query}'")
                    else:
                        print(f"'{args.query}' is new, saving LLM response to cache")
                        rewrite_response = client.chat.completions.create(messages=rewrite_message, model=model)
                        query = rewrite_response.choices[0].message.content
                        previous_rewrite_queries[args.query] = query
                        with open(LLM_REWRITE_QUERY_PATH, "wb") as f:
                            pl.dump(previous_rewrite_queries, f)
                case "expand":
                    previous_expand_queries: dict[str, str] = {}
                    try:
                        with open(LLM_EXPAND_QUERY_PATH, "rb") as f:
                            previous_expand_queries = pl.load(f)
                    except FileNotFoundError:
                        pass

                    expand_message: list[ChatCompletionMessageParam] = [
                        {
                            "role": "user",
                            "content": f"""Expand the user-provided movie search query below with related terms.

                            Add synonyms and related concepts that might appear in movie descriptions.
                            Keep expansions relevant and focused.
                            Output only the additional terms; they will be appended to the original query.

                            Examples:
                            - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
                            - "action movie with bear" -> "action thriller bear chase fight adventure"
                            - "comedy with bear" -> "comedy funny bear humor lighthearted"

                            User query: "{args.query}"
                            """
                        }
                    ]
                    if args.query in previous_expand_queries:
                        query = previous_expand_queries[args.query]
                        print(f"'{args.query}' submitted previously, loading cached LLM response: '{query}'")
                    else:
                        print(f"'{args.query}' is new, saving LLM response to cache")
                        expand_response = client.chat.completions.create(messages=expand_message, model=model)
                        query = expand_response.choices[0].message.content
                        previous_expand_queries[args.query] = query
                        with open(LLM_EXPAND_QUERY_PATH, "wb") as f:
                            pl.dump(previous_expand_queries, f)
                case _:
                    query = args.query
            if args.enhance:
                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")
            rrf_search(query, args.k, args.limit)

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
