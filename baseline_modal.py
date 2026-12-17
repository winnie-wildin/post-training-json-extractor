"""Zero-shot SOB-style baseline on the evaluation set, run on Modal.

Usage: modal run baseline_modal.py --models "Qwen/Qwen3-8B,Qwen/Qwen3.5-4B"
Writes runs/baseline_<model_slug>.json with raw outputs + latency.
"""
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App("extract-eval")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.34.0", "pandas", "pyarrow", "hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir(HERE / "data", "/data")
)
hf_cache = modal.Volume.from_name("extract-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("extract-runs", create_if_missing=True)

# Exact SOB prompt (sob/common/prompts.py + sob/providers/vllm.py)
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

VL_MODELS = ("Qwen/Qwen3.5", "numind/NuExtract", "/runs/ckpt")


CAT2MOD = {"email": "text", "invoice": "image", "statement": "image", "payslip": "image", "receipt": "image",
           "call": "audio", "meeting": "audio"}


def load_records(extra: str = ""):
    import pandas as pd

    recs = []
    for cfg, path in [
        ("text", "/data/data/test-00000-of-00001.parquet"),
        ("image", "/data/image/train-00000-of-00001.parquet"),
        ("audio", "/data/audio/train-00000-of-00001.parquet"),
    ]:
        for r in pd.read_parquet(path).to_dict("records"):
            r["_modality"] = cfg
            recs.append(r)
    for path in filter(None, extra.split(",")):  # comma-separated extra JSONL files on the runs volume
        for line in open(f"/runs/{path.strip()}"):
            r = json.loads(line)
            r["_modality"] = CAT2MOD[r["source_category"]]
            recs.append(r)
    return recs


def user_msg(r, schema):
    return (
        f"Context:\n{r['context']}\n\n"
        f"Question: {r['question']}\n\n"
        f"Respond with JSON matching this schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"Return ONLY the JSON object.\n\n"
    )


@app.function(image=image, gpu="RTX-PRO-6000", timeout=1500, volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol})
def run_model(model_id: str, n_latency: int = 0, extra: str = "", spec: int = 0):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    from huggingface_hub import snapshot_download
    t0 = time.time()
    if model_id.startswith("/runs"):
        runs_vol.reload()
    else:
        snapshot_download(model_id)
        hf_cache.commit()  # cache weights even if engine init fails
    kw = dict(model=model_id, max_model_len=32768, trust_remote_code=True, gpu_memory_utilization=0.9)
    if model_id.startswith(VL_MODELS):
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    if spec:
        kw["speculative_config"] = {"method": "qwen3_next_mtp", "num_speculative_tokens": spec}
    llm = LLM(**kw)
    load_s = time.time() - t0
    hf_cache.commit()
    tok = llm.get_tokenizer()

    recs = load_records(extra)
    prompts, params, schemas = [], [], []
    for r in recs:
        schema = json.loads(r["json_schema"])
        schemas.append(schema)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg(r, schema)}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        params.append(SamplingParams(max_tokens=2048, temperature=0.0, structured_outputs=StructuredOutputsParams(json=schema)))

    t1 = time.time()
    outs = llm.generate(prompts, sampling_params=params)
    batch_s = time.time() - t1

    # Single-request latency (sequential, one at a time) on a spread of records
    lat = []
    # Sequential single requests; 0 = every record, which gives usable p95/p99.
    n = n_latency or len(recs)
    idx = list(range(0, len(recs), max(1, len(recs) // n)))[:n]
    for i in idx:
        s = time.time()
        llm.generate([prompts[i]], sampling_params=[params[i]], use_tqdm=False)
        lat.append({"i": i, "sec": time.time() - s, "in_tok": len(outs[i].prompt_token_ids)})

    results = []
    for r, o in zip(recs, outs):
        results.append({
            "record_id": r["record_id"],
            "modality": r["_modality"],
            "raw": o.outputs[0].text,
            "in_tok": len(o.prompt_token_ids),
            "out_tok": len(o.outputs[0].token_ids),
            "finish": o.outputs[0].finish_reason,
        })
    out = {"model_id": model_id, "load_s": load_s, "batch_s": batch_s, "latency": lat, "results": results}
    Path(f"/runs/baseline_{model_id.strip('/').replace('/', '_')}{f'_spec{spec}' if spec else ''}.json").write_text(json.dumps(out))
    runs_vol.commit()
    return out


@app.local_entrypoint()
def main(models: str, extra: str = "", n_latency: int = 0):
    ids = [m.strip() for m in models.split(",") if m.strip()]
    out_dir = HERE / "runs"
    out_dir.mkdir(exist_ok=True)
    # single model -> .remote so `modal run --detach` keeps it alive if this client disconnects
    kw = {"extra": extra, "n_latency": n_latency}
    it = [run_model.remote(ids[0], **kw)] if len(ids) == 1 else run_model.map(ids, kwargs=kw, return_exceptions=True)
    for res in it:
        if isinstance(res, Exception):
            print("FAILED:", repr(res)[:2000])
            continue
        p = out_dir / f"baseline_{res['model_id'].replace('/', '_')}.json"
        p.write_text(json.dumps(res))
        lats = sorted(x["sec"] for x in res["latency"])
        print(f"{res['model_id']}: load {res['load_s']:.0f}s batch {res['batch_s']:.0f}s "
              f"latency median {lats[len(lats)//2]:.2f}s max {lats[-1]:.2f}s -> {p}")
