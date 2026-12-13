from rag_bm25_engine import BM25Engine, tokenize
from rag_bm25_engine.cli import main


def test_tokenizers():
    assert tokenize("Running, databases!") == ["running", "databases"]
    assert tokenize("running databases", "stem-lite") == ["runn", "databas"]


def test_search_and_boost():
    engine = BM25Engine()
    engine.add("a", title="sqlite wal", body="storage engine")
    engine.add("b", title="cooking", body="sqlite is mentioned once in body text here")
    results = engine.search("sqlite")
    assert results[0]["id"] == "a"


def test_persistence(tmp_path):
    engine = BM25Engine()
    engine.add("a", title="alpha", body="beta gamma")
    path = tmp_path / "index.json"
    engine.save(path)
    loaded = BM25Engine.load(path)
    assert loaded.search("gamma")[0]["id"] == "a"
    assert loaded.document_count == 1


def test_classic_vs_plus():
    classic = BM25Engine(plus=False)
    classic.add("a", body="rare term")
    assert classic.search("rare")


def test_cli(tmp_path, capsys):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text('{"id":"1","title":"alpha","body":"beta"}\n')
    assert main(["search", str(corpus), "beta", "--json"]) == 0
    assert '"id": "1"' in capsys.readouterr().out
