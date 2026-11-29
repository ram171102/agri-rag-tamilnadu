"""Evaluate grounded answering on the golden set.

Measures: refusal on unanswerable questions, answers on answerable ones, and
whether the cited pages include a labelled relevant page.

Usage:
  python eval\\run_generation_eval.py --ids q003 q011 q031     only these
  python eval\\run_generation_eval.py --limit 5                first 5 not yet done
  python eval\\run_generation_eval.py                          everything
Results are appended to eval/results/generation.jsonl, so a run can be stopped
and resumed. Use --tag to keep separate runs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.generate import Answerer  # noqa: E402

GOLDEN = ROOT / "eval" / "golden_set.jsonl"
OUTDIR = ROOT / "eval" / "results"


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(rows, golden):
    by_id = {q["id"]: q for q in golden}
    ans = [(by_id[r["id"]], r) for r in rows if by_id[r["id"]]["relevant"]]
    unans = [(by_id[r["id"]], r) for r in rows if not by_id[r["id"]]["relevant"]]

    print(f"\n=== {len(ans)} answerable, {len(unans)} unanswerable questions ===")
    secs = [r.get("seconds", 0) for r in rows]
    if secs:
        print(f"Average time per question: {sum(secs) / len(secs):.0f}s")

    if unans:
        refused = [(q, r) for q, r in unans if r["refused"]]
        by_score = sum(r["refused_by"] == "score" for _, r in refused)
        print(f"\nUnanswerable: refused {len(refused)}/{len(unans)}"
              f"  (by score guard {by_score}, by LLM {len(refused) - by_score})")
        for q, r in unans:
            if not r["refused"]:
                print(f"  ANSWERED  {q['id']}  top={r['top_score']}  {q['question'][:60]}")
                print(f"      -> {r['answer'][:160].replace(chr(10), ' ')}")

    if ans:
        answered = [(q, r) for q, r in ans if not r["refused"]]
        print(f"\nAnswerable: answered {len(answered)}/{len(ans)}")
        for q, r in ans:
            if r["refused"]:
                print(f"  REFUSED   {q['id']}  top={r['top_score']}  {q['question'][:60]}")
        ok = uncited = 0
        for q, r in answered:
            relevant = {(x["doc"], x["page"]) for x in q["relevant"]}
            cited = {(c["doc"], c["page"]) for c in r["cited"]}
            if not cited:
                uncited += 1
            elif relevant & cited:
                ok += 1
        print(f"Of answered: cites a relevant page {ok}/{len(answered)}, cites nothing {uncited}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--min-score", type=float, default=None)
    ap.add_argument("--tag", default="generation")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    golden = read_jsonl(GOLDEN)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / f"{args.tag}.jsonl"

    if not args.summary_only:
        done = {r["id"] for r in read_jsonl(out)}
        todo = [q for q in golden if q["id"] not in done and (not args.ids or q["id"] in args.ids)]
        if args.limit:
            todo = todo[: args.limit]
        answerer = Answerer(min_score=args.min_score)
        with open(out, "a", encoding="utf-8") as f:
            for n, q in enumerate(todo, start=1):
                t0 = time.time()
                r = answerer.answer(q["question"])
                r["id"], r["seconds"] = q["id"], round(time.time() - t0, 1)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                status = "refused" if r["refused"] else "answered"
                print(f"[{n}/{len(todo)}] {q['id']}  {r['seconds']}s  {status}")

    summarize(read_jsonl(out), golden)
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()