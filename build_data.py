"""Build train/val jsonl from the generators with fixed, disjoint seed ranges.

Usage: python build_data.py v2 invoice=1100 statement=1100 email=650 call=650 --val 60
"""
import collections
import json
import random
import sys

import jsonschema

from gen import call, email, invoice, payslip, statement

GENS = {"invoice": invoice, "statement": statement, "email": email, "call": call, "payslip": payslip}
OFFSET = {"invoice": 1, "statement": 2, "email": 3, "call": 4, "payslip": 5}


def make(name, n, base):
    out = []
    for i in range(n):
        r = GENS[name].generate(random.Random(OFFSET[name] * 10_000_000 + base + i))
        jsonschema.validate(json.loads(r["ground_truth"]), json.loads(r["json_schema"]))
        out.append(r)
    return out


BASE = int(sys.argv[sys.argv.index("--base") + 1]) if "--base" in sys.argv else 0


def main():
    tag = sys.argv[1]
    counts = {k: int(v) for k, v in (a.split("=") for a in sys.argv[2:] if "=" in a)}
    nval = int(sys.argv[sys.argv.index("--val") + 1]) if "--val" in sys.argv else 0
    train, val = [], []
    for name, n in counts.items():
        train += make(name, n, BASE)
        val += make(name, nval, 5_000_000)  # disjoint seed range
    random.Random(0).shuffle(train)
    for split, recs in (("train", train), ("val", val)):
        if not recs:
            continue
        with open(f"data/{split}_{tag}.jsonl", "w") as f:
            for i, r in enumerate(recs):
                if split == "val":
                    r["record_id"] = f"syn-{tag}-{i}"
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        arr = sum('"type": "array"' in r["json_schema"] for r in recs)
        L = sorted(len(r["context"]) for r in recs)
        print(split, len(recs), dict(collections.Counter(r["source_category"] for r in recs)),
              f"with_array={arr / len(recs):.0%} ctx_median={L[len(L) // 2]} max={L[-1]}")


if __name__ == "__main__":
    main()
