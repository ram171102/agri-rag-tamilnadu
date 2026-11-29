"""Time retrieval + reranking over the golden-set questions (no LLM).

Usage: python eval\\measure_latency.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.retrieve import RerankedRetriever  # noqa: E402

with open(ROOT / "eval" / "golden_set.jsonl", encoding="utf-8-sig") as f:
    questions = [json.loads(line)["question"] for line in f if line.strip()]

retriever = RerankedRetriever()
retriever.search(questions[0], k=5)  # warm-up, not counted

times = []
for n, q in enumerate(questions, start=1):
    t0 = time.perf_counter()
    retriever.search(q, k=5)
    times.append(time.perf_counter() - t0)
    print(f"  {n}/{len(questions)}", end="\r", flush=True)

times.sort()
p = lambda x: times[min(len(times) - 1, int(x * len(times)))]
print(f"\n{len(times)} queries (retrieval + reranker, CPU, warm)")
print(f"median {statistics.median(times):.2f}s   p95 {p(0.95):.2f}s   max {times[-1]:.2f}s")