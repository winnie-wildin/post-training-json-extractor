"""Run the evaluation set through an API model on OpenRouter, with the same prompt as baseline_modal.py.

Writes runs/api_<model>.json in the same format as the vLLM runs, so score.py scores it unchanged.
Usage: OPENROUTER_API_KEY=... python api_eval.py z-ai/glm-5.2 [--reasoning none|low|default] [--workers 8]
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
SPLITS = [("text", "data/data/test-00000-of-00001.parquet"),
          ("image", "data/image/train-00000-of-00001.parquet"),
          ("audio", "data/audio/train-00000-of-00001.parquet")]

# Same text as baseline_modal.py (copied so this script doesn't import Modal).
SYSTEM_PROMPT = (
    "Answer the question using only the provided context. "
    "Return a valid JSON object that strictly follows the given JSON schema. "
    "Do not output anything except the JSON object.\n\n"
    "Rules:\n"
    "- No explanations: Do not include reasoning, analysis, or any sentences outside the JSON.\n"
    "- No markdown: Do not wrap the JSON in code blocks or add formatting like ``` or 'json'.\n"
    "- No extra text: Do not add prefixes or suffixes such as 'Answer:' or 'Output:'.\n"
    "- Follow the schema exactly: Use only the keys defined in the schema and ensure correct data types.\n"
    "- Include all required fields: Every field listed as required in the schema must appear in the JSON.\n"
    "- If unknown, return null: If the context does not contain the answer, set the field value to null instead of guessing."
)


def user_msg(r, schema):
    return (f"Context:\n{r['context']}\n\nQuestion: {r['question']}\n\n"
            f"Respond with JSON matching this schema:\n{json.dumps(schema, indent=2)}\n\nReturn ONLY the JSON object.\n\n")


def call(model, r, reasoning, key, params, retries=4):
    schema = json.loads(r["json_schema"])
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg(r, schema)}],
        "max_tokens": 16384 if reasoning != "none" else 2048,
        "response_format": {"type": "json_schema", "json_schema": {"name": "extraction", "strict": True, "schema": schema}},
        "provider": {"require_parameters": True},  # only route to providers that honour structured outputs
        "usage": {"include": True},
    }
    if "temperature" in params:  # some reasoning models reject it, and require_parameters would then find no provider
        body["temperature"] = 0
    if reasoning == "none":
        body["reasoning"] = {"enabled": False}
    elif reasoning != "default":
        body["reasoning"] = {"effort": reasoning}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(retries):
        t = time.time()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                d = json.loads(resp.read())
            if "choices" not in d:
                raise RuntimeError(str(d)[:300])
            ch, u = d["choices"][0], d.get("usage", {})
            return {"record_id": r["record_id"], "modality": r["_modality"], "raw": ch["message"].get("content") or "",
                    "in_tok": u.get("prompt_tokens", 0), "out_tok": u.get("completion_tokens", 0),
                    "reasoning_tok": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                    "cost": u.get("cost", 0.0), "finish": ch.get("finish_reason"), "provider": d.get("provider"),
                    "sec": time.time() - t}
        except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, TimeoutError) as e:
            err = e.read().decode()[:1500] if isinstance(e, urllib.error.HTTPError) else str(e)
            if "invalid_json_schema" in err and body["response_format"]["json_schema"]["strict"]:
                # OpenAI's strict mode needs every property listed in `required`; some eval schemas don't do that.
                body["response_format"]["json_schema"]["strict"] = False
                req = urllib.request.Request(req.full_url, data=json.dumps(body).encode(), headers=dict(req.header_items()))
                continue
            time.sleep(2 ** attempt)
    return {"record_id": r["record_id"], "modality": r["_modality"], "raw": "", "in_tok": 0, "out_tok": 0,
            "reasoning_tok": 0, "cost": 0.0, "finish": f"error: {err}", "provider": None, "sec": 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--reasoning", default="none", choices=["none", "low", "medium", "high", "default"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--redo-errors", action="store_true", help="re-run only failed records of an existing run file")
    a = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    recs = []
    for mod, p in SPLITS:
        for r in pd.read_parquet(HERE / p).to_dict("records"):
            r["_modality"] = mod
            recs.append(r)
    if a.limit:
        recs = recs[:a.limit]
    tag = f"{a.model}{'' if a.reasoning == 'default' else '@' + a.reasoning}"
    path = HERE / "runs" / f"api_{tag.replace('/', '_').replace('@', '_')}.json"
    prev = json.loads(path.read_text()) if a.redo_errors else None
    if prev:
        bad = {x["record_id"] for x in prev["results"] if str(x["finish"]).startswith("error")}
        recs = [r for r in recs if r["record_id"] in bad]
    with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=60) as resp:
        params = next(m.get("supported_parameters") or [] for m in json.loads(resp.read())["data"] if m["id"] == a.model)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(lambda r: call(a.model, r, a.reasoning, key, params), recs))
    if prev:
        fixed = {x["record_id"]: x for x in results}
        results = [fixed.get(x["record_id"], x) for x in prev["results"]]
    out = {"model_id": tag, "load_s": 0.0, "batch_s": time.time() - t0,
           # API latency is per request under concurrency, not sequential single requests like the vLLM runs.
           "latency": [{"i": i, "sec": x["sec"], "in_tok": x["in_tok"]} for i, x in enumerate(results) if x["sec"]],
           "results": results}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out))
    cost = sum(x["cost"] or 0 for x in results)
    errs = [x for x in results if str(x["finish"]).startswith("error")]
    print(f"{tag}: {len(results)} records, {len(errs)} errors, cost ${cost:.4f} "
          f"(${cost / len(results) * 1000:.2f} per 1k docs), wall {out['batch_s']:.0f}s -> {path}")
    if errs:
        print("first error:", errs[0]["finish"])


if __name__ == "__main__":
    main()
