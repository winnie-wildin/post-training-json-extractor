"""LoRA SFT of Qwen3.5-4B on synthetic SOB-style records, on Modal.

Data: upload train/val jsonl to the extract-runs volume first.
Usage:
  modal run --detach train_modal.py --run-name lora_v1 --train-file data/train_v1.jsonl --epochs 2
  modal run train_modal.py --run-name lora_v4s --train-file data/train_v4s.jsonl --epochs 1 --lr 3e-5 \
      --init /runs/ckpt/lora_v3          # continue from v3
Output: /runs/ckpt/<run-name> (merged bf16 weights + tokenizer/processor), loadable by vLLM.
"""
import json
import math
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App("extract-train")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0", "transformers==5.22.2", "peft", "accelerate", "hf_transfer",
                 "flash-linear-attention", "pillow", "torchvision")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
hf_cache = modal.Volume.from_name("extract-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("extract-runs", create_if_missing=True)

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
    return (
        f"Context:\n{r['context']}\n\n"
        f"Question: {r['question']}\n\n"
        f"Respond with JSON matching this schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"Return ONLY the JSON object.\n\n"
    )


TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkvz|in_proj_ba|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)$"


def add_mtp(out_dir, base):
    """transformers drops Qwen3.5's mtp.* tensors on save; copy them back from the base checkpoint."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    base_idx = json.load(open(hf_hub_download(base, "model.safetensors.index.json")))["weight_map"]
    mtp = {k: f for k, f in base_idx.items() if k.startswith("mtp.")}
    if not mtp:
        return 0
    tensors = {}
    for f in set(mtp.values()):
        with safe_open(hf_hub_download(base, f), "pt") as sf:
            for k in sf.keys():
                if k in mtp:
                    tensors[k] = sf.get_tensor(k)
    save_file(tensors, str(Path(out_dir) / "model-mtp.safetensors"), metadata={"format": "pt"})
    idx_p = Path(out_dir) / "model.safetensors.index.json"
    if idx_p.exists():
        idx = json.load(open(idx_p))
    else:
        idx = {"metadata": {}, "weight_map": {}}
        from safetensors import safe_open as so
        with so(str(Path(out_dir) / "model.safetensors"), "pt") as sf:
            idx["weight_map"] = {k: "model.safetensors" for k in sf.keys()}
    for k in tensors:
        idx["weight_map"][k] = "model-mtp.safetensors"
    json.dump(idx, open(idx_p, "w"), indent=2)
    return len(tensors)


@app.function(image=image, timeout=1800, volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol})
def fix_ckpt(run_name: str, base: str = "Qwen/Qwen3.5-4B"):
    n = add_mtp(f"/runs/ckpt/{run_name}", base)
    runs_vol.commit()
    return f"added {n} mtp tensors to {run_name}"


@app.function(image=image, gpu="RTX-PRO-6000", timeout=3 * 3600,
              volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol})
def train(run_name: str, train_path: str, base: str = "Qwen/Qwen3.5-4B", epochs: float = 2.0, init: str = "",
          lr: float = 1e-4, rank: int = 32, grad_accum: int = 8, max_len: int = 16384, max_steps: int = -1):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base)
    if init: runs_vol.reload()
    model = AutoModelForImageTextToText.from_pretrained(init or base, dtype=torch.bfloat16, device_map="cuda")
    print("init weights from", init or base)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    peft_cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=TARGETS, bias="none")
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    names = sorted({n.split(".")[-1] for n, m in model.named_modules() if hasattr(m, "lora_A")})
    print("LoRA module types:", names)

    # ---- data ----
    recs = [json.loads(l) for l in open(f"/runs/{train_path}")]
    examples = []
    for r in recs:
        schema = json.loads(r["json_schema"])
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg(r, schema)}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        target = json.dumps(json.loads(r["ground_truth"]), ensure_ascii=False) + "<|im_end|>\n"
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(t_ids) > max_len:
            continue
        examples.append((p_ids, t_ids))
    print(f"{len(examples)}/{len(recs)} examples fit in {max_len} tokens; "
          f"mean len {sum(len(a)+len(b) for a,b in examples)/len(examples):.0f}")
    if len(examples) == 0:
        raise SystemExit("no data")
    print("SAMPLE PROMPT TAIL:", repr(tok.decode(examples[0][0][-40:])), "TARGET:", repr(tok.decode(examples[0][1])[:200]))

    import random
    rnd = random.Random(0)
    total_micro = int(math.ceil(len(examples) * epochs))
    total_steps = total_micro // grad_accum if max_steps < 0 else max_steps
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    warm = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total_steps)))))

    order = []
    while len(order) < total_steps * grad_accum:
        idx = list(range(len(examples)))
        rnd.shuffle(idx)
        order += idx
    model.train()
    step, run_loss, run_tok = 0, 0.0, 0
    for step in range(total_steps):
        for j in range(grad_accum):
            p_ids, t_ids = examples[order[step * grad_accum + j]]
            ids = torch.tensor([p_ids + t_ids], device="cuda")
            labels = torch.tensor([[-100] * len(p_ids) + t_ids], device="cuda")
            out = model(input_ids=ids, labels=labels)
            (out.loss / grad_accum).backward()
            run_loss += out.loss.item()
            run_tok += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == total_steps - 1:
            print(f"step {step+1}/{total_steps} loss {run_loss/run_tok:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"elapsed {time.time()-t0:.0f}s", flush=True)
            run_loss, run_tok = 0.0, 0

    # ---- merge + save in the original (vLLM-loadable) format ----
    out_dir = Path(f"/runs/ckpt/{run_name}")
    model.save_pretrained(str(out_dir / "adapter"))
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    AutoProcessor.from_pretrained(base).save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    print("mtp tensors added:", add_mtp(out_dir, base))
    # Record exactly what produced this checkpoint, so results can be traced back to a recipe.
    (out_dir / "run_config.json").write_text(json.dumps({
        "run_name": run_name, "train_path": train_path, "base": base, "init": init or base,
        "epochs": epochs, "lr": lr, "rank": rank, "alpha": 2 * rank, "grad_accum": grad_accum,
        "max_len": max_len, "n_train_examples": len(examples), "n_records": len(recs),
        "steps": total_steps, "train_seconds": round(time.time() - t0)}, indent=2))
    # sanity: saved tensor names must match the base checkpoint (what vLLM expects)
    from huggingface_hub import hf_hub_download
    base_keys = set(json.load(open(hf_hub_download(base, "model.safetensors.index.json")))["weight_map"])
    idx = out_dir / "model.safetensors.index.json"
    if idx.exists():
        new_keys = set(json.load(open(idx))["weight_map"])
    else:
        from safetensors import safe_open
        new_keys = set(safe_open(str(out_dir / "model.safetensors"), "pt").keys())
    print(f"KEYCHECK base={len(base_keys)} saved={len(new_keys)} missing={sorted(base_keys-new_keys)[:5]} "
          f"extra={sorted(new_keys-base_keys)[:5]}")
    runs_vol.commit()
    print(f"saved {out_dir} in {time.time()-t0:.0f}s total")
    return str(out_dir)


@app.local_entrypoint()
def fix(run_name: str):
    print(fix_ckpt.remote(run_name))


@app.local_entrypoint()
def main(run_name: str, train_file: str, epochs: float = 2.0, lr: float = 1e-4, rank: int = 32, max_steps: int = -1,
         init: str = ""):
    """--init /runs/ckpt/<run> continues from a merged checkpoint (e.g. v3) instead of the base model."""
    print(train.remote(run_name, train_file, epochs=epochs, lr=lr, rank=rank, max_steps=max_steps, init=init))
