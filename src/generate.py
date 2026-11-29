"""Grounded answer generation: retrieve, ask a local LLM, return answer + citations.

Usage: python src\\generate.py "How is blast disease controlled in paddy?"
"""
import json
import os
import re
import sys
import urllib.error
import urllib.request

try:
    from src.retrieve import RerankedRetriever
except ModuleNotFoundError:  # run directly as a script from src\
    from retrieve import RerankedRetriever

LLM = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
NOT_FOUND = "Answer not found"

SYSTEM = (
    "You answer questions from farmers using ONLY the numbered passages provided, "
    "which come from Tamil Nadu agriculture documents.\n"
    "Rules:\n"
    "- Use only facts stated in the passages. Do not use outside knowledge.\n"
    f"- If the passages do not contain the answer, reply with exactly: {NOT_FOUND}\n"
    "- After each fact, cite the passage number in square brackets, like [2].\n"
    "- If passages from different years give different values, state each value with its year.\n"
    "- Answer in simple English, in at most 5 sentences."
)


def build_messages(question, hits):
    blocks = [
        f"[{i}] ({h['title']}, {h['year']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    ]
    user = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def to_source(h):
    """Public view of a retrieved chunk (page numbers are PDF pages)."""
    return {
        "doc": h["doc"],
        "title": h["title"],
        "year": h["year"],
        "page": h["page"],
        "score": round(h["score"], 2),
        "snippet": h["text"][:400],
    }


def ask_ollama(messages, model=LLM, num_ctx=6144):
    # num_ctx matters: Ollama's default context is small and silently cuts the passages.
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            return json.loads(resp.read())["message"]["content"].strip()
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(f"Cannot reach Ollama at {OLLAMA_URL} ({e}). Start Ollama and retry.")


def is_refusal(answer):
    return NOT_FOUND.lower() in answer.lower()[:80]


class Answerer:
    def __init__(self, k=5, min_score=None, model=LLM, retriever=None):
        self.retriever = retriever or RerankedRetriever()
        self.k, self.min_score, self.model = k, min_score, model

    def answer(self, question, k=None):
        hits = self.retriever.search(question, k=k or self.k)
        top_score = hits[0]["score"]
        sources = [to_source(h) for h in hits]
        base = {"question": question, "top_score": round(top_score, 3), "sources": sources}

        if self.min_score is not None and top_score < self.min_score:
            return {**base, "answer": NOT_FOUND, "refused": True, "refused_by": "score", "cited": []}

        text = ask_ollama(build_messages(question, hits), model=self.model)
        refused = is_refusal(text)
        numbers = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
        cited = [] if refused else [sources[n - 1] for n in numbers if 1 <= n <= len(sources)]
        return {
            **base,
            "answer": text,
            "refused": refused,
            "refused_by": "llm" if refused else None,
            "cited": cited,
        }


if __name__ == "__main__":
    question = " ".join(sys.argv[1:])
    try:
        result = Answerer().answer(question)
    except RuntimeError as e:
        sys.exit(str(e))
    print("\n" + result["answer"])
    print("\nCited sources:")
    for s in result["cited"] or []:
        print(f"  {s['doc']}  ({s['year']})  p.{s['page']}")
    if not result["cited"]:
        print("  (none)")
    print(f"\nTop reranker score: {result['top_score']}")