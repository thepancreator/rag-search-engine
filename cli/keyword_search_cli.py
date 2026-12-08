import argparse
from lib.keyword_search import *
from lib.search_utils import *

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    build = subparsers.add_parser(name="build", help="Rebuild stored search indices")

    tf = subparsers.add_parser(name="tf", help="Find term occurrence frequency in given doc_id")
    tf.add_argument("doc_id", type=int, help="Document ID")
    tf.add_argument("term", type=str, help="Search term")

    idf = subparsers.add_parser(name="idf", help="Inverse frequecny search")
    idf.add_argument("term", type=str, help="Inverse frequency search query")

    tfidf = subparsers.add_parser(name="tfidf", help="Term search with tfidf rated results")
    tfidf.add_argument("doc_id", type=int, help="Document ID")
    tfidf.add_argument("term", type=str, help="Search term")

    bm25_idf_parser = subparsers.add_parser(name="bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Search term")

    bm25_tf_parser = subparsers.add_parser(name="bm25tf", help="Get BM25 TF score for a given term in a given document")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Search term")
    bm25_tf_parser.add_argument("k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 k1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter")

    args = parser.parse_args()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            results = keyword_search( args.query)
            i = 1
            for result in results:
                if i > 5:
                    break
                print(f"{i}. ID: {result["id"]}, Title: {result["title"]}")
                i += 1

        case "build":
            build_command()

        case "tf":
            print(f"Finding frequency of '{args.term}' in document ID {args.doc_id}")
            tf = tf_command(args.doc_id, args.term)
            print(f"'{args.term}' was found {tf} time(s) in document {args.doc_id}")

        case "idf":
            print(f"Finding inverse frequency of '{args.term}'")
            idf = idf_command(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")

        case "tfidf":
            idf = idf_command(args.term)
            tf = tf_command(args.doc_id, args.term)
            tf_idf = idf * tf
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")

        case "bm25idf":
            bm25idf = bm25_idf_command(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")

        case "bm25tf":
            bm25tf = bm25_tf_command(args.doc_id, args.term, args.k1, args.b)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25tf:.2f}")

        case _:
           parser.print_help()


if __name__ == "__main__":
   main()
