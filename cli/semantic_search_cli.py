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
    _ = chunk.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Optional chunk size")
    _ = chunk.add_argument("--overlap", type=int, default=0, help="Chunk overlapping size")

    semantic_chunk_parser = subparsers.add_parser(name="semantic-chunk", help="Semantic meaning text chunking")
    _ = semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk")
    _ = semantic_chunk_parser.add_argument("--max-chunk-size", type=int, default=DEFAULT_SEMANTIC_CHUNK_SIZE, help="Chunk size")
    _ = semantic_chunk_parser.add_argument("--overlap", type=int, default=0, help="Chunk overlap size")

    embed_chunk_parser = subparsers.add_parser(name="embed-chunks", help="Embed semantic document chunks")

    search_chunked_parser = subparsers.add_parser(name="search-chunked", help="Semantically search by chunks")
    _ = search_chunked_parser.add_argument("query", type=str, help="Search query")
    _ = search_chunked_parser.add_argument("--limit", type=int, default=5, help="Search results limit")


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
            chunk_text(args.text, args.chunk_size, args.overlap)
        case "semantic-chunk":
            semantic_chunk_text(args.text, args.max_chunk_size, args.overlap)
        case "embed-chunks":
            embed_chunks()
        case "search-chunked":
            search_chunked(args.query, args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
