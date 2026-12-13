"""CLI for rag-bm25-engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import BM25Engine


def build_parser():
    p = argparse.ArgumentParser(
        prog="rag-bm25-engine", description="Pure-Python BM25+ search over JSONL docs."
    )
    sub = p.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search", help="search a JSONL corpus")
    search.add_argument("corpus", type=Path, help="JSONL with id/title/body")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=10)
    search.add_argument("--tokenizer", choices=["standard", "stem-lite"], default="standard")
    search.add_argument("--no-plus", action="store_true", help="use classic BM25 instead of BM25+")
    search.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        engine = BM25Engine(tokenizer=args.tokenizer, plus=not args.no_plus)
        for line in args.corpus.read_text(encoding="utf-8").splitlines():
            if line.strip():
                doc = json.loads(line)
                engine.add(doc["id"], doc.get("title", ""), doc.get("body", doc.get("text", "")))
        results = engine.search(args.query, top_k=args.top_k)
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            for result in results:
                print(f"{result['id']}: {result['score']}")
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
