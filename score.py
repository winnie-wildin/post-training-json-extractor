"""Score runs/baseline_*.json with SOB's official evaluate.py + per-field error buckets.

Usage: python score.py runs/baseline_X.json [...]
"""
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "sob"))
from evaluate import flatten_leaf_paths  # noqa: E402

PARQ = {
    "text": HERE / "data/data/test-00000-of-00001.parquet",
    "image": HERE / "data/image/train-00000-of-00001.parquet",
    "audio": HERE / "data/audio/train-00000-of-00001.parquet",
}
METRICS = ["leaf_value_em", "value_token_f1", "schema_compliance", "hier_path_recall", "path_set_f1", "type_precision", "strict_json_em"]
COMPUTE_WORDS = ("sum", "total", "number of", "count", "days", "difference", "saving", "computed", "worked out",
                 "largest", "smallest", "most", "least", "average", "net ", "after", "final", "minus", "x ", "value of")


def load_gold():
    gold = {}
    for mod, p in PARQ.items():
        for r in pd.read_parquet(p).to_dict("records"):
            r["_modality"] = mod
            gold[r["record_id"]] = r
    import glob
    cat2mod = {"email": "text", "invoice": "image", "statement": "image", "payslip": "image", "receipt": "image",
               "call": "audio"}
    for f in glob.glob(str(HERE / "data/val_*.jsonl")) + glob.glob(str(HERE / "data/real/*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            r["_modality"] = cat2mod[r["source_category"]]
            gold[r["record_id"]] = r
    return gold


def field_descs(schema, prefix=""):
    """path -> description (arrays use [*])."""
    out = {}
    if not isinstance(schema, dict):
        return out
    for k, sub in (schema.get("properties") or {}).items():
        p = f"{prefix}.{k}" if prefix else k
        out[p] = (sub.get("description") or "")
        out.update(field_descs(sub, p))
        if "items" in sub:
            out.update(field_descs(sub["items"], p + "[*]"))
    return out


def wild(path):
    import re
    return re.sub(r"\[\d+\]", "[*]", path)


def base(mod):
    return mod.rsplit("-", 1)[-1]


def parse(raw):
    try:
        return json.loads(raw)
    except Exception:
        return raw


def main(paths):
    gold = load_gold()
    for path in paths:
        run = json.loads(Path(path).read_text())
        mid = run["model_id"]
        slug = mid.replace("/", "_")
        outdir = HERE / "eval" / slug
        by_mod = defaultdict(list)
        buckets = Counter()
        bucket_by_mod = defaultdict(Counter)
        for res in run["results"]:
            g = gold[res["record_id"]]
            cand = parse(res["raw"])
            gt = json.loads(g["ground_truth"])
            schema = json.loads(g["json_schema"])
            meta = {k: v for k, v in g.items() if k not in ("context", "question", "json_schema", "ground_truth",
                                                           "validated_output", "candidate_response", "record_id", "_modality")}
            meta.update({"record_id": g["record_id"], "model_id": mid,
                         "difficulty": g.get("question_difficulty") or g.get("schema_complexity")})
            # synthetic validation and real held-out test sets are scored separately from the main eval
            gkey = next((p for p in ("syn-", "real-") if res["record_id"].startswith(p)), "") + res["modality"]
            by_mod[gkey].append({
                "metadata": json.loads(json.dumps(meta, default=str)),
                "input": {"context": g["context"], "question": g["question"], "json_schema": schema},
                "output": {"candidate_response": cand, "ground_truth": gt},
                "eval_info": {"input_tokens": res["in_tok"], "output_tokens": res["out_tok"]},
            })
            # error buckets per leaf
            descs = field_descs(schema)
            gl = flatten_leaf_paths(gt)
            pl = flatten_leaf_paths(cand) if isinstance(cand, (dict, list)) else {}
            for p, gv in gl.items():
                d = descs.get(wild(p), "").lower()
                kind = "computed" if any(w in d for w in COMPUTE_WORDS) or "computed" in p.lower() or "analysis" in p.lower() else "extracted"
                if p not in pl:
                    b = "missing_path"
                elif pl[p] == gv:
                    b = "correct"
                elif gv is None:
                    b = "hallucinated(gt null)"
                elif pl[p] is None:
                    b = "wrongly_null"
                else:
                    b = f"wrong_{kind}"
                buckets[b] += 1
                bucket_by_mod[gkey][b] += 1

        print(f"\n===== {mid}  (batch {run['batch_s']:.0f}s for {len(run['results'])}; load {run['load_s']:.0f}s)")
        lats = sorted(x["sec"] for x in run["latency"])
        pct = lambda q: lats[min(len(lats) - 1, int(q * len(lats)))]
        print(f"single-request latency (n={len(lats)}): p50 {pct(.5):.2f}s  p95 {pct(.95):.2f}s  "
              f"p99 {pct(.99):.2f}s  max {lats[-1]:.2f}s")
        trunc = sum(r["finish"] != "stop" for r in run["results"])
        print(f"truncated outputs: {trunc}")
        print(f"{'modality':8s} " + " ".join(f"{m[:10]:>10s}" for m in METRICS) + "  overall6")
        allrows = []
        for mod, recs in by_mod.items():
            f = outdir / f"response_{slug}_{mod}.jsonl"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
            subprocess.run([sys.executable, str(HERE / "sob/evaluate.py"), str(f), "--modality", base(mod),
                            "--output-root", str(outdir / "sob_eval"), "--bootstrap-samples", "50"],
                           check=True, capture_output=True, cwd=HERE / "sob")
            stem = f.stem.removeprefix("response_")
            for sfx in ("_audio", "_image"):
                if stem.endswith(sfx) and base(mod) == sfx[1:]:
                    stem = stem[: -len(sfx)]
            summ = json.loads((outdir / "sob_eval" / base(mod) / stem.split("/")[-1] / "eval_summary.json").read_text())
            m = {k: v["mean"] for k, v in summ["summary"]["overall_weighted"]["metrics"].items()}
            ov = sum(m[k] for k in METRICS) / len(METRICS)
            allrows.append((mod, m, ov))
            print(f"{mod:8s} " + " ".join(f"{m[k]*100:10.1f}" for k in METRICS) + f"  {ov*100:8.1f}")
        # Per document type. Token F1 sits next to exact match because free-text fields
        # (meetings especially) get zero EM for correct paraphrases.
        cat_of = {r: gold[r]["source_dataset"] if r.startswith("real-") else gold[r].get("source_category", "?")
                  for r in (x["record_id"] for x in run["results"])}
        per_cat = defaultdict(lambda: [0, 0.0, 0.0])
        for rec_file in outdir.glob("sob_eval/*/*/eval_records.jsonl"):
            pre = next((p for p in ("syn-", "real-") if p in rec_file.parent.name), "")
            for line in rec_file.read_text().splitlines():
                r = json.loads(line)
                c = per_cat[pre + cat_of.get(r["record_id"], "?")]
                c[0] += 1; c[1] += r["leaf_value_em"]; c[2] += r["value_token_f1"]
        print(f"{'category':16s} {'n':>4s} {'value_em':>9s} {'token_f1':>9s}")
        for cat, (n, em, f1) in sorted(per_cat.items()):
            print(f"{cat:16s} {n:4d} {em/n*100:9.1f} {f1/n*100:9.1f}")
        summary = {"model_id": mid, "latency": {"p50": pct(.5), "p95": pct(.95), "p99": pct(.99), "max": lats[-1], "n": len(lats)},
                   "truncated": trunc, "modality": {mod: {**m, "overall6": ov} for mod, m, ov in allrows},
                   "category": {c: {"n": n, "value_em": em / n, "token_f1": f1 / n} for c, (n, em, f1) in per_cat.items()}}
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
        tot = sum(buckets.values())
        print("leaf buckets (all):", {k: f"{v} ({v/tot:.0%})" for k, v in buckets.most_common()})
        for mod, c in bucket_by_mod.items():
            t = sum(c.values())
            print(f"  {mod}:", {k: f"{v/t:.0%}" for k, v in c.most_common()})


if __name__ == "__main__":
    main(sys.argv[1:])
