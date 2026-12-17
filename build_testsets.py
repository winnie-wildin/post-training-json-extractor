"""Build real, held-out test sets from public receipt datasets. Never train on these.

- SROIE 2019 test split (347 scanned receipts): company, date, address, total.
- CORD v2 test split (100 receipts): line items, subtotal, tax, service, total, cash, change.

Context is the dataset's own OCR text lines (no images are used), the same text-only setting as the main eval.
Writes data/real/sroie.jsonl and data/real/cord.jsonl in the same record format as data/val_*.jsonl, so
baseline_modal.py (--extra) and score.py pick them up.

Usage: python build_testsets.py
"""
import json
import re
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

HERE = Path(__file__).parent
OUT = HERE / "data" / "real"
NULL = "Use null if the document does not state it."


def s(desc):
    return {"type": ["string", "null"], "description": f"{desc} {NULL}"}


def n(desc):
    return {"type": ["number", "null"], "description": f"{desc} Give a JSON number without currency symbols or "
                                                      f"thousands separators. {NULL}"}


def obj(props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def record(rid, ctx, question, schema, gt, dataset):
    return {"record_id": rid, "source_category": "receipt", "source_dataset": dataset, "schema_complexity": "medium",
            "context": ctx, "question": question, "json_schema": json.dumps(schema), "ground_truth": json.dumps(gt)}


# ---------------------------------------------------------------- SROIE

SROIE_SCHEMA = obj({
    "company": s("Name of the company or shop that issued the receipt, exactly as printed."),
    "date": s("Receipt date exactly as printed, without the time."),
    "address": s("Address of the company exactly as printed, with its lines joined by single spaces."),
    "total": n("Total amount paid."),
})


def _num(x):
    try:
        return float(re.sub(r"[^0-9.\-]", "", x))
    except (TypeError, ValueError):
        return None


def build_sroie():
    root = Path(snapshot_download("ryanznie/SROIE_2019_with_labels", repo_type="dataset",
                                  allow_patterns=["test/box/*", "test/entities/*"]))
    recs = []
    for ent in sorted((root / "test/entities").glob("*.txt")):
        box = root / "test/box" / ent.name
        if not box.exists():
            continue
        lines = [ln.split(",", 8)[8].strip() for ln in box.read_text(errors="replace").splitlines() if ln.count(",") >= 8]
        e = json.loads(ent.read_text(errors="replace"))
        gt = {"company": e.get("company") or None, "date": e.get("date") or None,
              "address": e.get("address") or None, "total": _num(e.get("total"))}
        recs.append(record(f"real-sroie-{ent.stem}", "\n".join(lines),
                           "Extract the receipt header and total.", SROIE_SCHEMA, gt, "sroie-2019"))
    return recs


# ---------------------------------------------------------------- CORD

CORD_SCHEMA = obj({
    "items": {"type": "array", "description": "Every purchased item line, in the order printed.",
              "items": obj({
                  "name": {"type": "string", "description": "Item name exactly as printed."},
                  "quantity": {"type": ["number", "null"], "description": f"Quantity bought. {NULL}"},
                  "price": n("Price printed on the item line (the line total)."),
              })},
    "subtotal": n("Subtotal before tax and service."),
    "tax": n("Tax amount."),
    "service_charge": n("Service charge amount."),
    "total": n("Total amount due."),
    "cash_paid": n("Cash tendered."),
    "change": n("Change given back."),
})


def _idr(x):
    """CORD prices are whole rupiah printed with '.' or ',' as thousands separators."""
    if x is None:
        return None
    if isinstance(x, list):
        x = x[0]
    neg = str(x).strip().startswith("-")
    d = re.sub(r"[^0-9]", "", str(x))
    return (-int(d) if neg else int(d)) if d else None


def _qty(x):
    if x is None:
        return None
    if isinstance(x, list):
        x = x[0]
    m = re.search(r"\d+(?:[.,]\d+)?", str(x))
    return float(m.group().replace(",", ".")) if m else None


def cord_context(g):
    """OCR text of a CORD receipt: words grouped by row_id, rows top to bottom, words left to right."""
    rows = defaultdict(list)
    for line in g["valid_line"]:
        for w in line["words"]:
            q = w["quad"]
            rows[w["row_id"]].append(((q["y1"] + q["y3"]) / 2, q["x1"], w["text"]))
    ordered = sorted(rows.values(), key=lambda ws: sum(w[0] for w in ws) / len(ws))
    return "\n".join(" ".join(t for _, _, t in sorted(ws, key=lambda w: w[1])) for ws in ordered)


def cord_menu(gp):
    menu = gp.get("menu", [])
    return [menu] if isinstance(menu, dict) else menu


def cord_name(m):
    return m.get("nm") if isinstance(m.get("nm"), str) else " ".join(m.get("nm") or [])


def build_cord():
    p = hf_hub_download("naver-clova-ix/cord-v2", "data/test-00000-of-00001-9c204eb3f4e11791.parquet",
                        repo_type="dataset")
    import pandas as pd
    recs = []
    for i, g in enumerate(pd.read_parquet(p, columns=["ground_truth"]).ground_truth):
        g = json.loads(g)
        ctx = cord_context(g)
        gp = g["gt_parse"]
        items = [{"name": cord_name(m), "quantity": _qty(m.get("cnt")), "price": _idr(m.get("price"))}
                 for m in cord_menu(gp) if m.get("nm")]
        st, tot = gp.get("sub_total") or {}, gp.get("total") or {}
        gt = {"items": items, "subtotal": _idr(st.get("subtotal_price")), "tax": _idr(st.get("tax_price")),
              "service_charge": _idr(st.get("service_price")), "total": _idr(tot.get("total_price")),
              "cash_paid": _idr(tot.get("cashprice")), "change": _idr(tot.get("changeprice"))}
        recs.append(record(f"real-cord-{i:03d}", ctx, "Extract the purchased items and the totals from this receipt.",
                           CORD_SCHEMA, gt, "cord-v2"))
    return recs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("sroie", build_sroie), ("cord", build_cord)):
        recs = fn()
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(f"{name}: {len(recs)} records -> {OUT / f'{name}.jsonl'}")


if __name__ == "__main__":
    main()
