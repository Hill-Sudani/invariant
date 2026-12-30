"""64 fixed prompts from Dolly-15k (CC BY-SA 3.0), seeded, spread over its task categories and lengths."""
import json, random, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf8")]
rng = random.Random(20261229); by = {}
for i, r in enumerate(rows):
    text = r["instruction"] + ("\n\n" + r["context"] if r["context"] else "")
    if 20 <= len(text) <= 2400: by.setdefault(r["category"], []).append((i, text))
cats = sorted(by); out = []
for k in range(64):
    i, t = by[cats[k % len(cats)]].pop(rng.randrange(len(by[cats[k % len(cats)]])))
    out.append({"id": k, "dolly_index": i, "category": cats[k % len(cats)], "text": t})
with open("data/prompts.jsonl", "w", newline="\n", encoding="utf8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=True) + "\n")
