"""List answered questions whose citations miss the labelled pages, or cite nothing."""
import json

golden = {}
with open("eval/golden_set.jsonl", encoding="utf-8-sig") as f:
    for line in f:
        if line.strip():
            q = json.loads(line)
            golden[q["id"]] = q

with open("eval/results/generation.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

for r in rows:
    q = golden[r["id"]]
    if r["refused"] or not q["relevant"]:
        continue
    relevant = {(x["doc"], x["page"]) for x in q["relevant"]}
    cited = {(c["doc"], c["page"]) for c in r["cited"]}
    if cited and relevant & cited:
        continue
    kind = "CITES NOTHING" if not cited else "CITES OTHER PAGE"
    print("=" * 70)
    print(f"{r['id']}  {kind}  {q['question']}")
    print("  expected:", sorted((d[:20], p) for d, p in relevant))
    print("  cited:   ", sorted((d[:20], p) for d, p in cited))
    print("  answer:  ", r["answer"][:380].replace("\n", " "))