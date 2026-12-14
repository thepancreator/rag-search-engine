import argparse

from lib.constants import *
from lib.semantic_search import *


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify = subparsers.add_parser(name="verify", help="Verify semantic search model")

    embed = subparsers.add_parser(name="embed-query", help="Get text embedding")
    _ = embed.add_argument("text", type=str, help="Text to embed")

    verify_embed = subparsers.add_parser(name="verify-embeddings", help="Verify movie mebeddings")

    search = subparsers.add_parser(name="search", help="Semantic search")
    _ = search.add_argument("query", type=str, help="Search query")
    _ = search.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum search term results")

    chunk = subparsers.add_parser(name="chunk", help="Basic input chunking")
    _ = chunk.add_argument("text", type=str, help="Text to chunk")
    _ = chunk.add_argument("--chunk-size", type=int, default=200, help="Optional chunk size")

    args = parser.parse_args()
    match args.command:
        case "verify":
            verify_model()
        case "embed-query":
            embed_text(args.text)
        case "verify-embeddings":
            verify_embeddings()
        case "search":
            semantic_search(args.query, args.limit)
        case "chunk":
                words = args.text.split()
                print(f"Chunking {len(args.text)} characters")
                i = 1
                while(words):
                    try:
                        print(f"{i}. ", end='')
                        i += 1
                        for _ in range(args.chunk_size):
                            print(words.pop(0), end=" ")
                        print()
                    except IndexError:
                        print()
                        break
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
