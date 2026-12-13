"""Pure-Python BM25/BM25+ inverted index with persistence."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text, tokenizer="standard"):
    tokens = _TOKEN.findall((text or "").lower())
    if tokenizer == "stem-lite":
        stemmed = []
        for token in tokens:
            for suffix in ("ing", "edly", "edly", "ed", "es", "s"):
                if len(token) > 4 and token.endswith(suffix):
                    token = token[: -len(suffix)]
                    break
            stemmed.append(token)
        return stemmed
    if tokenizer == "standard":
        return tokens
    raise ValueError(f"unknown tokenizer: {tokenizer}")


@dataclass(frozen=True, slots=True)
class Bm25Params:
    k1: float = 1.2
    b: float = 0.75
    delta: float = 1.0


class BM25Engine:
    def __init__(self, params=None, tokenizer="standard", field_boosts=None, plus=True):
        self.params = params or Bm25Params()
        self.tokenizer = tokenizer
        self.field_boosts = dict(field_boosts or {"title": 2.0, "body": 1.0})
        self.plus = bool(plus)
        self.docs: dict[str, dict] = {}
        self._df: Counter = Counter()
        self._avg_len = 0.0

    def add(self, doc_id, title="", body="", fields=None):
        fields = dict(fields or {})
        if title:
            fields.setdefault("title", title)
        if body:
            fields.setdefault("body", body)
        field_tokens = {
            name: tokenize(str(value), self.tokenizer) for name, value in fields.items()
        }
        doc = {
            "id": str(doc_id),
            "fields": {k: " ".join(v) for k, v in field_tokens.items()},
            "tokens": field_tokens,
        }
        old = self.docs.get(str(doc_id))
        if old:
            for term in old["unique_terms"]:
                self._df[term] -= 1
        unique = set()
        boosts = {}
        length = 0.0
        for field_name, tokens in field_tokens.items():
            boost = float(self.field_boosts.get(field_name, 1.0))
            counts = Counter(tokens)
            for term, count in counts.items():
                boosts[term] = boosts.get(term, 0.0) + boost * count
                unique.add(term)
            length += len(tokens) * boost
        doc["term_freq"] = dict(boosts)
        doc["unique_terms"] = unique
        doc["length"] = length
        self.docs[str(doc_id)] = doc
        for term in unique:
            self._df[term] += 1
        self._rebuild_avg()
        return str(doc_id)

    def _rebuild_avg(self):
        if not self.docs:
            self._avg_len = 0.0
            return
        self._avg_len = sum(d["length"] for d in self.docs.values()) / len(self.docs) or 1.0

    def _idf(self, term):
        df = self._df.get(term, 0)
        n = len(self.docs)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query, top_k=10):
        terms = tokenize(query, self.tokenizer)
        if not terms or not self.docs:
            return []
        k1, b, delta = self.params.k1, self.params.b, self.params.delta
        results = []
        for doc in self.docs.values():
            score = 0.0
            for term in terms:
                freq = doc["term_freq"].get(term, 0.0)
                if not freq:
                    continue
                denom = freq + k1 * (1 - b + b * doc["length"] / self._avg_len)
                component = self._idf(term) * (freq * (k1 + 1)) / denom
                if self.plus:
                    component += self._idf(term) * delta
                score += component
            if score > 0:
                results.append({"id": doc["id"], "score": round(score, 6)})
        results.sort(key=lambda item: -item["score"])
        return results[: int(top_k)]

    def save(self, path):
        data = {
            "params": {"k1": self.params.k1, "b": self.params.b, "delta": self.params.delta},
            "tokenizer": self.tokenizer,
            "field_boosts": self.field_boosts,
            "plus": self.plus,
            "docs": [{"id": d["id"], "fields": d["fields"]} for d in self.docs.values()],
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        engine = cls(
            params=Bm25Params(**data.get("params", {})),
            tokenizer=data.get("tokenizer", "standard"),
            field_boosts=data.get("field_boosts"),
            plus=data.get("plus", True),
        )
        for doc in data.get("docs", []):
            engine.add(doc["id"], fields=doc.get("fields", {}))
        return engine

    @property
    def document_count(self):
        return len(self.docs)
