"""Hybrid search: keywords (BM25) plus embedding similarity, with one score from 0 to 1.

A raw BM25 score has no fixed meaning, so it cannot tell us "nothing matches". We divide it by the
best score this query could possibly reach. Query words that the knowledge base has never seen stay
in the divisor, so unfamiliar tickets get low scores and the assistant can say it does not know.

Keywords catch exact names and error codes; embeddings catch the same problem in other words.
"""
import math
from collections import Counter

from . import config, embedder
from .text import clauses, codes, tokens

K1, B = 1.2, 0.4
MAX_CLAUSES = 12      # keeps very long tickets fast


class Retriever:
    def __init__(self, docs: list[dict], vectors=None):
        self.docs, self.vectors = docs, vectors
        self.mode = "bm25" if vectors is None else "hybrid"
        self.limits = config.SEARCH[self.mode]
        # The problem text counts twice: new tickets describe problems, not fixes.
        self.bags = [Counter(tokens(" ".join([d["problem"], d["problem"], d["root_cause"], d["solution"],
                                              *d["steps"]]))) for d in docs]
        self.lengths = [sum(b.values()) for b in self.bags]
        self.avg = sum(self.lengths) / max(1, len(docs))
        df = Counter(w for b in self.bags for w in b)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.unknown_idf = math.log(1 + (n + 0.5) / 0.5)

    def _bm25(self, query: str) -> list[float]:
        terms = sorted(set(tokens(query)))
        best = sum(self.idf.get(w, self.unknown_idf) for w in terms) * (K1 + 1) or 1.0
        out = []
        for bag, length in zip(self.bags, self.lengths):
            norm = K1 * (1 - B + B * length / self.avg)
            out.append(sum(self.idf[w] * bag[w] * (K1 + 1) / (bag[w] + norm) for w in terms if w in bag) / best)
        return out

    def _semantic(self, queries: list[str]) -> list[list[float]]:
        low, high = config.COSINE_RANGE
        cosines = embedder.encode_queries(queries) @ self.vectors.T
        return ((cosines - low) / (high - low)).clip(0, 1).tolist()

    def scores(self, queries: list[str]) -> list[list[float]]:
        """One list of document scores per query."""
        rows = [self._bm25(q) for q in queries]
        if self.vectors is not None:
            w = config.KEYWORD_WEIGHT
            rows = [[w * k + (1 - w) * s for k, s in zip(*pair)] for pair in zip(rows, self._semantic(queries))]
        for q, row in zip(queries, rows):
            wanted = set(codes(q))
            for i, d in enumerate(self.docs):
                if wanted & set(d["codes"]):
                    # An exact error code always counts as a match, even when extra text dilutes the rest.
                    row[i] = min(1.0, max(row[i] + self.limits["code_bonus"], self.limits["min_score"]))
        return rows

    def search(self, query: str, k: int = 8) -> list[dict]:
        """Best documents for the whole ticket and for each of its clauses."""
        best, *parts = self.scores([query, *clauses(query)[:MAX_CLAUSES]])
        clause_of = [None] * len(best)
        for number, row in enumerate(parts):
            for i, s in enumerate(row):
                if 0.9 * s > best[i]:
                    best[i], clause_of[i] = 0.9 * s, number
        order = sorted(range(len(best)), key=lambda i: (-best[i], i))[:k]
        return [{"doc": self.docs[i], "score": round(best[i], 4), "clause": clause_of[i]}
                for i in order if best[i] > 0]
