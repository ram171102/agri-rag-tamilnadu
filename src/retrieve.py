"""Retrievers: naive dense, hybrid (dense + BM25 with RRF), and hybrid + reranker.

Usage: python src\\retrieve.py [--hybrid | --rerank] "your question"
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

CHUNKS = Path("data/processed/chunks.jsonl")
EMB = Path("data/processed/embeddings.npy")
MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# bge models work best with this prefix on the query side only
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "of", "in", "on", "for", "to",
    "and", "or", "how", "what", "which", "who", "when", "where", "does", "do",
    "be", "by", "with", "under", "from", "at", "as", "it", "this", "that",
}


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class NaiveRetriever:
    def __init__(self):
        with open(CHUNKS, encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.emb = np.load(EMB)
        self.model = SentenceTransformer(MODEL)

    def _dense_scores(self, query):
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        return self.emb @ q  # cosine similarity (vectors are normalized)

    def search(self, query, k=5):
        scores = self._dense_scores(query)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


class HybridRetriever(NaiveRetriever):
    """Dense + BM25, fused with Reciprocal Rank Fusion.

    "score" stays the dense cosine of each chunk (comparable with the naive
    retriever); "rrf" is the fused score used for ranking.
    """

    def __init__(self, pool=50, rrf_k=60):
        super().__init__()
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.pool = pool
        self.rrf_k = rrf_k

    def search(self, query, k=5):
        dense = self._dense_scores(query)
        sparse = self.bm25.get_scores(tokenize(query))

        rankings = [np.argsort(-dense)[: self.pool]]
        if sparse.max() > 0:  # skip BM25 if no query term appears anywhere
            rankings.append(np.argsort(-sparse)[: self.pool])

        fused = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank)

        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [
            {**self.chunks[i], "score": float(dense[i]), "rrf": fused[i]}
            for i in top
        ]


class RerankedRetriever(HybridRetriever):
    """Hybrid candidates re-scored by a cross-encoder.

    "score" becomes the reranker score, so score analysis in the eval shows
    whether it separates answerable from unanswerable questions.
    """

    def __init__(self, candidates=30):
        super().__init__()
        self.reranker = CrossEncoder(RERANK_MODEL, max_length=512)
        self.candidates = candidates

    def search(self, query, k=5):
        cands = super().search(query, k=max(k, self.candidates))
        scores = self.reranker.predict([(query, c["text"]) for c in cands])
        order = np.argsort(-scores)[:k]
        return [{**cands[i], "dense": cands[i]["score"], "score": float(scores[i])} for i in order]


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = "rerank" if "--rerank" in args else "hybrid" if "--hybrid" in args else "naive"
    query = " ".join(a for a in args if not a.startswith("--"))
    retriever = {"naive": NaiveRetriever, "hybrid": HybridRetriever, "rerank": RerankedRetriever}[mode]()
    for rank, hit in enumerate(retriever.search(query), start=1):
        print(f"\n#{rank}  score={hit['score']:.3f}  {hit['doc']}  p.{hit['page']}")
        print(hit["text"][:300].replace("\n", " "), "...")