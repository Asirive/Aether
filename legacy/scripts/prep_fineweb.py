"""Stream the first ~N bytes of FineWeb-Edu (sample-10BT) to a jsonl of documents.

    python scripts/prep_fineweb.py data/fineweb_edu_80mb.jsonl 80000000
"""
import sys, json
from datasets import load_dataset
out, target = sys.argv[1], int(sys.argv[2])
ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
n = b = 0
with open(out, "w") as f:
    for ex in ds:
        t = ex["text"]
        f.write(json.dumps(t) + "\n")
        n += 1; b += len(t.encode())
        if b >= target: break
print(n, b)
