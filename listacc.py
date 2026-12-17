import json, sys, collections
sys.path.insert(0, "sob")
from evaluate import flatten_leaf_paths
gold = {json.loads(l)["record_id"]: json.loads(l) for l in open("data/val_v2.jsonl")}
for f in sys.argv[1:]:
    run = json.load(open(f))
    st = collections.defaultdict(lambda: [0, 0])
    lat = sorted(run["latency"], key=lambda x: -x["sec"])[:3]
    for r in run["results"]:
        if r["record_id"] not in gold: continue
        g = gold[r["record_id"]]
        gt = flatten_leaf_paths(json.loads(g["ground_truth"]))
        try: p = flatten_leaf_paths(json.loads(r["raw"]))
        except Exception: p = {}
        for k, v in gt.items():
            key = (g["source_category"], "list" if "[" in k else "scalar")
            st[key][0] += 1; st[key][1] += p.get(k) == v
    print(f, {f"{a}/{b}": f"{100*c/n:.0f}% (n={n})" for (a, b), (n, c) in sorted(st.items())})
    print("  slowest:", [(x["i"], round(x["sec"], 1), x["in_tok"]) for x in lat])
