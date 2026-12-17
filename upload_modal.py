"""Upload a merged checkpoint from the extract-runs volume to a public HF repo.

HF_TOKEN must be set locally; it is passed to the job as an in-memory secret (not stored in Modal).
Usage: HF_TOKEN=... modal run upload_modal.py --run-name lora_v1 --repo user/name
"""
import os

import modal

app = modal.App("extract-upload")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub", "hf_transfer").env(
    {"HF_HUB_ENABLE_HF_TRANSFER": "1"})
runs_vol = modal.Volume.from_name("extract-runs")

CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
tags: [structured-output, extraction, json]
---
# {name}

LoRA fine-tune (merged) of Qwen/Qwen3.5-4B for schema-guided JSON extraction from long text
(emails, OCR'd invoices/bank statements, call transcripts). Trained only on synthetic data.
Loads with vLLM like the base model; use thinking disabled and guided JSON decoding.
"""


@app.function(image=image, volumes={"/runs": runs_vol}, timeout=3600,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def upload(run_name: str, repo: str):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    path = f"/runs/ckpt/{run_name}"
    api.create_repo(repo, private=False, exist_ok=True)
    with open(f"{path}/README.md", "w") as f:
        f.write(CARD.format(name=repo.split("/")[-1]))
    api.upload_folder(folder_path=path, repo_id=repo, ignore_patterns=["adapter/*"],
                      commit_message=f"upload {run_name}")
    files = api.list_repo_files(repo)
    return f"https://huggingface.co/{repo}  ({len(files)} files)"


@app.local_entrypoint()
def main(run_name: str, repo: str):
    print(upload.remote(run_name, repo))
