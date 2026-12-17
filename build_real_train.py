"""Training records from the CORD v2 *train* split (800 receipts). The CORD and SROIE test splits stay held out.

Schemas are not the fixed test schema: field subsets, names, nesting and descriptions are sampled with the same
build_record() used by the synthetic generators, so the model learns the task rather than one prompt. SROIE's
train split is deliberately not used, so the SROIE test set measures transfer to an unseen receipt source.

Usage: python build_real_train.py   -> data/train_cord.jsonl
"""
import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import HfFileSystem

from build_testsets import _idr, _qty, cord_context, cord_menu, cord_name
from gen.common import Field, build_record

HERE = Path(__file__).parent
REPO = "datasets/naver-clova-ix/cord-v2/data"
QUESTIONS = ["Extract the purchased items and the totals from this receipt.", "Read this receipt and fill in the schema.",
             "Pull the line items and payment figures from this receipt.", "Fill in the requested receipt fields."]


def fields(gp):
    menu = [m for m in cord_menu(gp) if m.get("nm")]
    one = lambda x: (x[0] if x else {}) if isinstance(x, list) else (x or {})
    st, tot = one(gp.get("sub_total")), one(gp.get("total"))
    items = [{"name": cord_name(m), "quantity": _qty(m.get("cnt")), "unit_price": _idr(m.get("unitprice")),
              "amount": _idr(m.get("price"))} for m in menu]
    qtys = [i["quantity"] for i in items]
    amounts = [i["amount"] for i in items]
    top_ok = items and None not in amounts and amounts.count(max(amounts)) == 1
    F = [
        Field(["subtotal", "sub_total"], "Subtotal before tax and service.", "number", _idr(st.get("subtotal_price")), group="totals", weight=1.5),
        Field(["discount", "discount_amount"], "Discount amount as printed.", "number", _idr(st.get("discount_price")), group="totals", weight=0.6),
        Field(["service_charge", "service"], "Service charge amount.", "number", _idr(st.get("service_price")), group="totals", weight=1.0),
        Field(["tax", "tax_amount"], "Tax amount.", "number", _idr(st.get("tax_price")), group="totals", weight=1.2),
        Field(["total", "total_amount", "grand_total", "amount_due"],
              random.choice(["Total amount due.", "Total of the bill.", "Final bill total (not the cash handed over)."]),
              "number", _idr(tot.get("total_price")), group="totals", weight=3.0),
        Field(["cash_paid", "cash_tendered", "cash"], "Cash tendered by the customer.", "number", _idr(tot.get("cashprice")), group="payment", weight=2.0),
        Field(["change", "change_given"], "Change given back.", "number", _idr(tot.get("changeprice")), group="payment", weight=2.0),
        Field(["card_amount", "credit_card_paid"], "Amount paid by card.", "number", _idr(tot.get("creditcardprice")), group="payment", weight=0.7),
        Field(["item_count", "number_of_items"], "Number of distinct item lines.", "integer", len(items), group="analysis", weight=1.0),
        Field(["total_quantity", "units_bought"], "Total quantity of all item lines added together.", "number",
              sum(qtys) if items and None not in qtys else None, group="analysis", weight=0.8 if items and None not in qtys else 0),
        Field(["most_expensive_item", "largest_line_item"], "Name of the item line with the highest price, as printed.", "string",
              max(items, key=lambda i: i["amount"])["name"] if top_ok else None, group="analysis", weight=0.8 if top_ok else 0),
    ]
    F = [f for f in F if f.weight > 0]
    if items:
        F.append(Field(["items", "line_items", "menu_items"], "Every purchased item line, in the order printed.", "array", items,
                       items=[(["name", "item_name"], "Item name exactly as printed.", "string"),
                              (["quantity", "qty"], "Quantity bought.", "number"),
                              (["unit_price", "price_each"], "Price of one unit, if printed; null otherwise.", "number"),
                              (["amount", "price", "line_total"], "Price printed on the item line (the line total).", "number")],
                       weight=2.0))
    return F


def _norm(t):
    return " ".join(t.lower().split())


def main():
    # CORD's train and test splits share some identical receipts; drop any whose text matches a test receipt
    # (or that is a near copy: >80% word overlap, e.g. the same receipt re-scanned)
    test = [set(_norm(json.loads(l)["context"]).split()) for l in open(HERE / "data/real/cord.jsonl")]
    near = lambda w: any(len(w & t) / len(w | t) > 0.8 for t in test)
    dropped = 0
    fs = HfFileSystem()
    files = sorted(fs.glob(f"{REPO}/train-*.parquet"))
    out = []
    for f in files:
        with fs.open(f) as fh:  # range reads: only the ground_truth column is fetched, not the images
            gts = pd.read_parquet(fh, columns=["ground_truth"]).ground_truth
        for g in gts:
            g = json.loads(g)
            if near(set(_norm(cord_context(g)).split())):
                dropped += 1
                continue
            rng = random.Random(len(out) + 91_000_000)
            random.seed(len(out))
            F = fields(g["gt_parse"])
            must = ["items"] if any(x.names[0] == "items" for x in F) and rng.random() < 0.6 else []
            out.append(build_record(F, rng, context=cord_context(g), question=rng.choice(QUESTIONS),
                                    source_category="receipt", layout="cord", n_min=3, n_max=9, must=must))
        print(f, len(out))
    p = HERE / "data" / "train_cord.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(len(out), "records ->", p, f"(dropped {dropped} that duplicate a test receipt)")


if __name__ == "__main__":
    main()
