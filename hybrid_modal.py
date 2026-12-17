"""Axis C `infer-hybrid` on bank statements: the model reads rows, code does the totals.

Pass 1: the model lists every transaction row (date, narration, debit, credit, balance) with guided JSON.
Code:   rows are checked against the running balance (debit/credit side and amount repaired from the balance
        change), then standard statement figures are computed (sums, counts over thresholds, per-month totals,
        extremes). The figure types are the same ones the training generator uses (gen/statement.py).
Pass 2: the model fills the original schema, with the computed figures appended to the context.

Only statement records are run; the other categories are copied from an existing single-pass run so the output
can be scored with score.py like any other run.

Usage:
  modal run hybrid_modal.py --model /runs/ckpt/lora_v3 --base-run runs/lora_v3.json
  python score.py runs/hybrid_lora_v3.json
"""
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import modal

from baseline_modal import SYSTEM_PROMPT, hf_cache, image, runs_vol, user_msg

HERE = Path(__file__).parent
app = modal.App("extract-hybrid")
image = image.add_local_python_source("baseline_modal")

ROWS_QUESTION = (
    "List every transaction row of this bank statement in the order printed, plus the opening balance and the "
    "statement period. Copy amounts as plain numbers."
)
NUM = {"type": ["number", "null"]}
ROWS_SCHEMA = {
    "type": "object",
    "properties": {
        "opening_balance": {**NUM, "description": "Balance at the start of the period."},
        "period_start": {"type": ["string", "null"], "description": "First date of the period, YYYY-MM-DD."},
        "period_end": {"type": ["string", "null"], "description": "Last date of the period, YYYY-MM-DD."},
        "transactions": {
            "type": "array",
            "description": "Every transaction row, in order.",
            "items": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "Transaction date, YYYY-MM-DD."},
                    "narration": {"type": "string", "description": "Description / narration exactly as printed."},
                    "debit": {**NUM, "description": "Withdrawal amount, null if this row is a credit."},
                    "credit": {**NUM, "description": "Deposit amount, null if this row is a debit."},
                    "balance": {**NUM, "description": "Running balance printed after this row."},
                },
                "required": ["date", "narration", "debit", "credit", "balance"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["opening_balance", "period_start", "period_end", "transactions"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- code side (pure python, testable locally)

def _close(a, b, tol=0.011):
    return a is not None and b is not None and abs(a - b) < tol


def repair_rows(opening, rows):
    """Use the running balance to fix debit/credit side and misread amounts. Returns (rows, opening, n_fixed)."""
    rows = [dict(r) for r in rows]
    if opening is None and rows and rows[0].get("balance") is not None:
        a = rows[0].get("debit") or rows[0].get("credit")
        if a:
            opening = rows[0]["balance"] + (rows[0].get("debit") or 0) - (rows[0].get("credit") or 0)
    fixed = 0

    def amount(r):
        return r.get("debit") if r.get("debit") is not None else r.get("credit")

    bals = [opening] + [r.get("balance") for r in rows]  # bals[i] = balance before row i, bals[i+1] = after

    def agrees(i):  # row i's printed amount matches its balance change
        return bals[i] is not None and bals[i + 1] is not None and _close(amount(rows[i]), abs(bals[i + 1] - bals[i]))

    n = len(rows)
    for i, r in enumerate(rows):
        if bals[i] is None or bals[i + 1] is None:
            continue
        delta = round(bals[i + 1] - bals[i], 2)
        a = amount(r)
        if agrees(i):
            if (delta < 0) != (r.get("debit") is not None):
                fixed += 1
                r["debit"], r["credit"] = (a, None) if delta < 0 else (None, a)
            continue
        # The amount disagrees with the balance change. Either the amount or the balance after this row was
        # misread. If skipping that balance makes the chain add up with the printed amounts, the balance is the
        # bad number; otherwise take the amount from the balance change.
        if a is not None and i + 2 <= n and bals[i + 2] is not None:
            b = amount(rows[i + 1])
            hit = [(x, y) for x in (1, -1) for y in (1, -1) if _close(bals[i + 2] - bals[i], x * a + y * b)] if b is not None else []
            if hit:  # repair the misread balance; the row's side follows from the sign that closes the chain
                x = hit[0][0]
                bals[i + 1] = round(bals[i] + x * a, 2)
                r["balance"] = bals[i + 1]
                r["debit"], r["credit"] = (a, None) if x < 0 else (None, a)
                fixed += 1
                continue
        fixed += 1
        r["debit"], r["credit"] = (abs(delta), None) if delta < 0 else (None, abs(delta))
    return rows, opening, fixed


def _kind(narr):
    n = re.sub(r"^[^A-Za-z0-9]+", "", narr or "").upper()
    if n.startswith("UPI/"):
        return "upi"
    if "ATM" in n:
        return "atm"
    if "SMS ALERT" in n:
        return "sms"
    return "other"


def _fmt(x):
    if x is None:
        return "not available"
    if isinstance(x, (int, str)):
        return str(x)
    s = f"{round(x, 2):.2f}"
    return s[:-3] if s.endswith(".00") else s


def compute_figures(p1):
    rows, opening, fixed = repair_rows(p1.get("opening_balance"), p1.get("transactions") or [])
    deb = [r for r in rows if r.get("debit") is not None]
    cre = [r for r in rows if r.get("credit") is not None]
    months = sorted({(r.get("date") or "")[:7] for r in rows if r.get("date")})
    start = p1.get("period_start") or (rows[0]["date"] if rows else None)
    end = p1.get("period_end") or (rows[-1]["date"] if rows else None)
    m1 = (start or "")[:7] or (months[0] if months else "")
    y, m = (int(m1[:4]), int(m1[5:7])) if re.match(r"\d{4}-\d{2}", m1) else (None, None)
    m2 = f"{y + (m // 12)}-{m % 12 + 1:02d}" if y else ""
    closing = rows[-1].get("balance") if rows else None
    bal_rows = [r for r in rows if r.get("balance") is not None]
    low = min(bal_rows, key=lambda r: r["balance"]) if bal_rows else None
    big_d = max(deb, key=lambda r: r["debit"]) if deb else None
    big_c = max(cre, key=lambda r: r["credit"]) if cre else None
    s = lambda rs, side: round(sum(r[side] for r in rs), 2)

    f = [
        ("Statement period start", start), ("Statement period end", end),
        ("Opening balance", opening), ("Closing balance (balance after the last row)", closing),
        ("Net change (closing minus opening)", round(closing - opening, 2) if closing is not None and opening is not None else None),
        ("Number of transaction rows", len(rows)),
        ("Sum of all debits", s(deb, "debit")), ("Sum of all credits", s(cre, "credit")),
        ("Number of debit transactions", len(deb)), ("Number of credit transactions", len(cre)),
        ("Sum of UPI debits (narration starts UPI/)", s([r for r in deb if _kind(r["narration"]) == "upi"], "debit")),
        ("Sum of debits that are not UPI", s([r for r in deb if _kind(r["narration"]) != "upi"], "debit")),
        ("Sum of ATM withdrawals", s([r for r in deb if _kind(r["narration"]) == "atm"], "debit")),
        ("Sum of SMS alert charges", s([r for r in deb if _kind(r["narration"]) == "sms"], "debit")),
    ]
    for label, mon in (("first", m1), ("second", m2)):
        in_m = lambda r: (r.get("date") or "").startswith(mon) if mon else False
        f.append((f"Sum of debits in the {label} calendar month of the period ({mon})", s([r for r in deb if in_m(r)], "debit")))
        f.append((f"Sum of credits in the {label} calendar month of the period ({mon})", s([r for r in cre if in_m(r)], "credit")))
    for t in (1000, 5000, 10000, 25000, 50000, 100000):
        f.append((f"Number of debits of {t:,} or more", sum(1 for r in deb if r["debit"] >= t)))
        f.append((f"Number of credits of {t:,} or more", sum(1 for r in cre if r["credit"] >= t)))
        f.append((f"Number of transactions (debit or credit) of {t:,} or more",
                  sum(1 for r in rows if (r.get("debit") or r.get("credit") or 0) >= t)))
    f += [
        ("Largest single debit", big_d and big_d["debit"]), ("Date of the largest debit", big_d and big_d["date"]),
        ("Largest single credit", big_c and big_c["credit"]), ("Date of the largest credit", big_c and big_c["date"]),
        ("Lowest balance after any transaction", low and low["balance"]),
        ("Date of the transaction after which the balance was lowest", low and low["date"]),
    ]
    text = "\n".join(f"- {k}: {_fmt(v)}" for k, v in f)
    return text, {"n_rows": len(rows), "n_fixed": fixed}


def pass2_context(context, figures):
    return (f"{context}\n\n---\nFigures computed by code from the transaction rows above "
            f"(use these for any totals, counts, extremes or dates they cover):\n{figures}")


# ---------------------------------------------------------------- GPU side

@app.function(image=image, gpu="RTX-PRO-6000", timeout=1800,
              volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol})
def run_hybrid(model_id: str, n_latency: int = 4):
    import pandas as pd
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    runs_vol.reload()
    t0 = time.time()
    llm = LLM(model=model_id, max_model_len=32768, trust_remote_code=True, gpu_memory_utilization=0.9,
              limit_mm_per_prompt={"image": 0, "video": 0})
    load_s = time.time() - t0
    tok = llm.get_tokenizer()

    recs = [r for r in pd.read_parquet("/data/image/train-00000-of-00001.parquet").to_dict("records")
            if r["source_category"] == "statement"]

    def prompt(context, question, schema):
        r = {"context": context, "question": question}
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg(r, schema)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    p1_params = SamplingParams(max_tokens=12000, temperature=0.0, structured_outputs=StructuredOutputsParams(json=ROWS_SCHEMA))

    def p2_params(schema):
        return SamplingParams(max_tokens=2048, temperature=0.0, structured_outputs=StructuredOutputsParams(json=schema))

    def run_one_batch(rs):
        p1 = llm.generate([prompt(r["context"], ROWS_QUESTION, ROWS_SCHEMA) for r in rs], sampling_params=p1_params)
        figs, p2_prompts, p2_ps = [], [], []
        for r, o in zip(rs, p1):
            try:
                text, stats = compute_figures(json.loads(o.outputs[0].text))
            except Exception as e:  # truncated or unparsable rows: fall back to no figures
                text, stats = "", {"error": repr(e)[:200]}
            figs.append((text, stats))
            ctx = pass2_context(r["context"], text) if text else r["context"]
            schema = json.loads(r["json_schema"])
            p2_prompts.append(prompt(ctx, r["question"], schema))
            p2_ps.append(p2_params(schema))
        p2 = llm.generate(p2_prompts, sampling_params=p2_ps)
        return p1, figs, p2

    t1 = time.time()
    p1, figs, p2 = run_one_batch(recs)
    batch_s = time.time() - t1

    results = []
    for r, o1, (text, stats), o2 in zip(recs, p1, figs, p2):
        results.append({
            "record_id": r["record_id"], "modality": "image", "raw": o2.outputs[0].text,
            "in_tok": len(o1.prompt_token_ids) + len(o2.prompt_token_ids),
            "out_tok": len(o1.outputs[0].token_ids) + len(o2.outputs[0].token_ids),
            "finish": o2.outputs[0].finish_reason, "p1_finish": o1.outputs[0].finish_reason,
            "p1_out_tok": len(o1.outputs[0].token_ids), "p1_raw": o1.outputs[0].text, "figures": text, **stats,
        })
    name = f"hybrid_{model_id.strip('/').split('/')[-1]}.json"
    out = {"model_id": f"{model_id}@hybrid", "load_s": load_s, "batch_s": batch_s, "latency": [], "results": results}
    Path(f"/runs/{name}").write_text(json.dumps(out))  # save before the latency loop
    runs_vol.commit()

    lat = []
    for i in range(0, len(recs), max(1, len(recs) // n_latency))[:n_latency]:
        s = time.time()
        run_one_batch([recs[i]])
        lat.append({"i": i, "sec": time.time() - s})

    out["latency"] = lat
    Path(f"/runs/{name}").write_text(json.dumps(out))
    runs_vol.commit()
    return out


@app.local_entrypoint()
def main(model: str = "/runs/ckpt/lora_v3", base_run: str = "runs/lora_v3.json"):
    res = run_hybrid.remote(model)
    base = json.loads(Path(base_run).read_text())
    hyb = {r["record_id"]: r for r in res["results"]}
    # statements from the hybrid run, everything else from the single-pass run
    res["results"] = [hyb.get(r["record_id"], r) for r in base["results"]]
    res["latency_note"] = "latency = pass 1 + code + pass 2, sequential, statements only"
    p = HERE / "runs" / f"hybrid_{model.strip('/').split('/')[-1]}.json"
    p.write_text(json.dumps(res))
    lats = sorted(x["sec"] for x in res["latency"])
    st = list(hyb.values())
    print(f"load {res['load_s']:.0f}s batch {res['batch_s']:.0f}s (35 statements) "
          f"latency median {lats[len(lats) // 2]:.2f}s max {lats[-1]:.2f}s")
    print(f"pass-1 rows: mean {sum(r.get('n_rows', 0) for r in st) / len(st):.0f}, "
          f"balance repairs {sum(r.get('n_fixed', 0) for r in st)}, "
          f"errors {sum(1 for r in st if 'error' in r)}, p1 truncated {sum(1 for r in st if r['p1_finish'] == 'length')}")
    print("->", p)
