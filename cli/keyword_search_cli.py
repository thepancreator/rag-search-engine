import argparse
from lib.keyword_search import keyword_search

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            results = keyword_search(args.query)
            i = 1
            for result in results:
                if i > 5:
                    break
                print(f"{i}. {result["title"]}")
                i += 1
        case _:
           parser.print_help()


if __name__ == "__main__":
   main()
