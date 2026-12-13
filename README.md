# rag-bm25-engine

Pure-Python BM25/BM25+ inverted index with custom tokenizers, field boosts, and JSON persistence.
Built with Python for RAG pipelines and local search, it is designed to run locally and be exercised entirely offline in tests.

## Problem

Keyword retrieval should be inspectable and dependency-free for small corpora. This engine implements BM25+ scoring, weighted fields, and save/load without external services.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Search a JSONL corpus:

```bash
rag-bm25-engine search docs.jsonl "sqlite wal" --top-k 5 --json
```

3. Python API:

```python
from rag_bm25_engine import BM25Engine

engine = BM25Engine(field_boosts={"title": 3.0, "body": 1.0})
engine.add("d1", title="SQLite", body="WAL mode text")
print(engine.search("sqlite"))
```

## Architecture

Documents store per-field token counts merged by field boosts. BM25+ adds the delta term to reduce short-document saturation effects. Indexes persist as JSON and rebuild on load.

## Usage

CLI flags: subcommand `search CORPUS QUERY`, `--top-k`, `--tokenizer {standard,stem-lite}`, `--no-plus`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
