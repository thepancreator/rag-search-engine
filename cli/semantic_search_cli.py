import argparse
from lib.semantic_search import *

def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify = subparsers.add_parser(name="verify", help="Verify semantic search model")

    embed = subparsers.add_parser(name="embed-text", help="Get text embedding")
    embed.add_argument("text", type=str, help="Text to embed")

    verify_embed = subparsers.add_parser(name="verify-embeddings", help="Verify movie mebeddings")

    args = parser.parse_args()
    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            embed_text(args.text)
        case "verify-embeddings":
            verify_embeddings()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
