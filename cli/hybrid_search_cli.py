import argparse

from lib.hybrid_search import *


def main() -> None:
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
            rrf_search(args.query, args.k, args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
