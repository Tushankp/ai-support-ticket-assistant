"""Keyword search (BM25) whose score is scaled to 0..1.

A raw BM25 score has no fixed meaning, so it cannot tell us "nothing matches". We divide it by the
best score this query could possibly reach. Query words that the knowledge base has never seen stay
in the divisor, so unfamiliar tickets get low scores and the assistant can say it does not know.
"""
import math
from collections import Counter

from . import config
from .text import clauses, codes, tokens

K1, B = 1.2, 0.4


class Retriever:
    def __init__(self, docs: list[dict]):
        self.docs = docs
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

    def scores(self, query: str) -> list[float]:
        wanted = set(codes(query))
        return [min(1.0, s + (config.CODE_BONUS if wanted & set(d["codes"]) else 0.0))
                for s, d in zip(self._bm25(query), self.docs)]

    def search(self, query: str, k: int = 8) -> list[dict]:
        """Best documents for the whole ticket and for each of its clauses."""
        best = self.scores(query)
        clause_of = [None] * len(best)
        for number, clause in enumerate(clauses(query)):
            for i, s in enumerate(self.scores(clause)):
                if 0.9 * s > best[i]:
                    best[i], clause_of[i] = 0.9 * s, number
        order = sorted(range(len(best)), key=lambda i: (-best[i], i))[:k]
        return [{"doc": self.docs[i], "score": round(best[i], 4), "clause": clause_of[i]}
                for i in order if best[i] > 0]
