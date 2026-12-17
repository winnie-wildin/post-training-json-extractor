# post-training-json-extractor

Post-training pipeline for **Qwen3.5-4B** (LoRA SFT, weight merging, and vLLM serving with Multi-Token Prediction) to extract structured JSON from noisy, long-context documents: GST invoices, bank statements, payslips, email threads, and call/meeting transcripts.

The repo implements an end-to-end iteration loop: deterministic synthetic data generation with code-computed ground truth, LoRA fine-tuning on Modal, vLLM evaluation with the SOB exact-leaf scorer, and error-driven dataset expansion across v1 → v2 → v3.

## Summary Results

![Accuracy vs cost per 1,000 documents](assets/accuracy_vs_cost.png)

Exact leaf-level JSON value accuracy on [`interfaze-ai/system-one-extraction`](https://huggingface.co/datasets/interfaze-ai/system-one-extraction) (130 records: 30 emails as text; 35 invoices and 35 bank statements as OCR text; 15 phone calls and 15 meetings as transcripts). Evaluated with vLLM 0.34 on an RTX PRO 6000 using guided JSON decoding, `temperature=0`, and thinking disabled.

| Model / Variant | Text | Image (OCR) | Audio (Transcript) | Median Latency |
| --- | --- | --- | --- | --- |
| NuExtract-2.0-8B (zero-shot) | 45.7 | 40.9 | 30.5 | 1.62 s |
| Nemotron-Nano-9B-v2 (zero-shot) | 60.1 | 46.6 | 33.3 | 2.29 s |
| Qwen3-8B (zero-shot) | 65.0 | 47.6 | 34.8 | 2.19 s |
| Qwen3.5-4B (zero-shot) | 71.5 | 51.2 | 38.9 | 1.29 s |
| Qwen3.5-2B + LoRA | 78.3 | 66.7 | 38.5 | 0.55 s |
| Qwen3.5-4B + LoRA v1 (1k records) | 86.5 | 66.5 | 48.6 | 1.09 s |
| Qwen3.5-4B + LoRA v2 (3.5k records) | 89.9 | 72.5 | 47.7 | 1.11 s |
| **Qwen3.5-4B + LoRA v3 (+1.7k records)** | **90.1** | **73.9** | **48.0** | 1.16 s |

**v3 breakdown by document type:** email `90.1`, invoice `86.4`, call `81.9`, bank statement `61.5`, meeting `15.6`.

**Weights on Hugging Face:** [v3](https://huggingface.co/shreyakommuri/sys1-extract-qwen3.5-4b-v3) · [v2](https://huggingface.co/shreyakommuri/sys1-extract-qwen3.5-4b-v2) · [v1](https://huggingface.co/shreyakommuri/sys1-extract-qwen3.5-4b-v1)

### Against API models

Same prompt, same 130 records, same scorer, called through OpenRouter with strict JSON-schema output. Cost is what OpenRouter reported for the run. Self-hosted cost assumes one RTX PRO 6000 at $3.39/h running full batches, so it is a lower bound for a lightly used server. API latency was measured with 8 concurrent requests over the network, so it is not directly comparable to the single-request local numbers.

| Model | Text | Image (OCR) | Audio (Transcript) | Bank statement | Meeting | Median Latency | Cost / 1k docs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B + LoRA v3 (self-hosted) | 90.1 | 73.9 | 48.0 | 61.5 | 14.0 | 1.16 s | $0.24 |
| GLM-5.2 (no reasoning) | 89.5 | 68.4 | 55.1 | 54.2 | 24.0 | 1.40 s | $3.56 |
| GPT-6 Luna (no reasoning) | 89.4 | 71.6 | 52.2 | 58.0 | 17.5 | 1.57 s | $0.70 |
| GPT-6.2 Sol (default reasoning) | 100 | 96.7 | 56.4 | 95.8 | 17.3 | 4.75 s | $17.96 |

* The fine-tuned 4B model is level with the two non-reasoning API models on mean accuracy at 3–15× lower cost. It is ahead on text and OCR documents and behind on transcripts.
* The reasoning model solves bank-statement aggregation (95.8 vs 61.5), which supports the view that statement errors come from single-pass arithmetic rather than reading. See the "code does the totals" experiment in `experiments/ROADMAP.md`.
* No model does well on meetings, including the reasoning one.
* MTP speculative decoding cuts single-request latency but did not change batched throughput in this setup (130 records: ~33 s without MTP, 36 s with), so it does not lower cost per document.

### Letting code do the totals

`hybrid_modal.py` splits bank statements into two passes: v3 lists every transaction row as JSON, Python checks the rows against the running balance and computes the figures (sums, counts over thresholds, per-month totals, extremes), and v3 then fills the original schema with those figures added to the context. Statement accuracy goes from 61.5 to 71.3 with no retraining. Almost every remaining error is a dropped or merged row in pass 1, not arithmetic. The catch is latency: generating the whole table takes about 58 s per statement on one GPU.

### Real held-out receipts

`build_testsets.py` builds two test sets that are never trained on, from the public SROIE 2019 (347 receipts) and CORD v2 (100 receipts) test splits, using their OCR text.

| Model | SROIE (EM / token F1) | CORD (EM / token F1) |
| --- | --- | --- |
| Qwen3.5-4B (zero-shot) | 80.5 / 95.6 | 63.3 / 63.5 |
| Qwen3.5-4B + LoRA v3 | 54.3 / 89.1 | 76.3 / 74.9 |
| Qwen3.5-4B + LoRA v4s | 82.6 / 95.1 | 88.2 / 86.2 |

v3 was better on CORD's item lines but worse on SROIE, almost entirely because it rewrote dates to ISO (date accuracy 5% vs 97%) even when the schema asked for the date as printed. Every date in v3's synthetic training data was ISO, so it learned to ignore the format instruction.

v4s is a 12-minute continued-SFT run from v3 on 1.25k records, with three changes:
- Date fields in the training schemas ask for ISO, "exactly as printed" or a named pattern, and the answer follows the request.
- Synthetic receipts put the total next to subtotal, tax, rounding, cash tendered and change.
- 300 records come from CORD's train split.

SROIE dates went 5% → 98% and SROIE totals 81% → 95%, with no SROIE data in training. The main 130-record eval held at 90.4 / 74.3 / 48.5. CORD's test score is no longer fully out-of-distribution for v4s; train receipts that duplicated or nearly duplicated test receipts were removed first.

## Error Analysis & Engineering Trade-offs

* **Single-pass arithmetic bottlenecks extraction:** Classifying errors after v1 showed that literal value copying was near 100%, whereas aggregations (sums and counts over 30–100 statement rows) were only 0–8% accurate. With reasoning disabled, the model has to aggregate dozens of rows in a single pass, which looks like a structural limit rather than only a data-volume issue.
* **Intermediate evidence fields improve list/aggregation grounding:** Roughly 40% of training schemas require extracting supporting rows (e.g., matching UPI transactions) alongside derived totals. On held-out synthetic statements, list accuracy improved from 57% (v1) to 74% (v2).
* **Post-training beats larger zero-shot baselines here:** Fine-tuned `Qwen3.5-4B` outperformed zero-shot `Qwen3-8B` and `Nemotron-Nano-9B-v2` across modalities while keeping latency lower.
* **4B + MTP beats downsizing to 2B:** `Qwen3.5-2B` + LoRA cut latency by ~0.6 s per request but dropped ~8 accuracy points. Keeping the 4B model and enabling Multi-Token Prediction (MTP) speculative decoding with 2 draft tokens reduced median latency from `1.11 s` to `0.59 s` (max from `2.70 s` to `1.11 s`) with no accuracy loss.

## Synthetic Data & Schema Design

Generators in `gen/` construct both the source document and the target JSON from shared structured state, so derived fields (line totals, GST splits, filtered sums, counts above thresholds, post-edit order states) are exact by construction. Schemas vary casing (`snake_case` vs. `camelCase`), field synonyms, nesting structure, and field descriptions to prevent brittle schema memorization, and every output is validated against its schema. With `--vary-formats`, date fields ask for ISO, "exactly as printed" or a named pattern (DD/MM/YY, MM/DD/YYYY, ...), and the ground truth follows the request.

| Module | Variants / Scope | Target Fields |
| --- | --- | --- |
| `gen/invoice.py` | 5 layouts (classic GST, ledger, modern, split tax, itemised) | Line items, GST splits, filtered totals, balance/amount due |
| `gen/statement.py` | 4 layouts (narration table, debit/credit cols, Dr/Cr amounts, passbook) | UPI/ATM totals, threshold counts, max debit, masked accounts |
| `gen/payslip.py` | 3 layouts | Earnings, deductions, LOP days, derived gross/net pay |
| `gen/receipt.py` | 4 regions (IN, MY, ID, US), 4 item layouts, split label/value OCR lines | Items, subtotal, tax, rounding, total vs cash tendered and change |
| `gen/email.py` | Multi-turn order threads | Final order state, cancelled/modified items, price updates |
| `gen/call.py` | Order and support transcripts | Added/dropped items, issues/complaints, participants |

## Training & Serving Implementation

* **LoRA configuration:** Rank `r=32`, `alpha=64` across all language-model projections (attention, linear attention `in_proj_*` / `out_proj`, and MLP), totaling ~65M trainable parameters (~1.4% of model weights).
* **Objective & schedule:** Assistant/JSON-only loss (prompt tokens masked), AdamW, cosine LR schedule, micro-batch size 1 with 8 gradient-accumulation steps in `bf16`.
  * **v1:** 1k records, 2 epochs.
  * **v2:** 3.5k records, 2 epochs, `lr=1e-4`.
  * **v3:** Continued from v2 for 1 epoch at `lr=5e-5` on 1.7k additional records (payslips, statements, and replay).
* **Checkpoint integrity & MTP support:** Adapters are merged into base weights post-training. Because `transformers` drops Qwen3.5's 15 `mtp.*` tensors during save, `train_modal.py` restores them from the base checkpoint and then checks tensor key parity against the base model (`738/738` tensors), so vLLM loads checkpoints with MTP available.
* **Serving:** `vllm serve` with `--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'` enables MTP decoding. The published chat template defaults to thinking off, since the model was trained without reasoning.

## Setup & Reproduction

Prerequisites: Python 3.12, a configured [Modal](https://modal.com) account, and a Hugging Face token (for uploading checkpoints).

```bash
pip install -r requirements.txt
modal setup
python download_data.py  # downloads evaluation dataset into data/
```

Run the pipeline end-to-end (use `spawn.py` and `poll.py` for detached execution on deployed Modal apps so long jobs survive laptop sleep):

```bash
# 1. Generate deterministic train/val splits and sync to Modal volume
python build_data.py v2 invoice=1100 statement=1100 email=650 call=650 --val 60
modal volume put extract-runs data/train_v2.jsonl /data/train_v2.jsonl
modal volume put extract-runs data/val_v2.jsonl /data/val_v2.jsonl

# 2. Train LoRA checkpoint (~95 min on an RTX PRO 6000)
modal run train_modal.py::main --run-name lora_v2 --train-file data/train_v2.jsonl --epochs 2

# 3. Evaluate via vLLM and score locally with SOB + list accuracy breakdown
modal run baseline_modal.py --models /runs/ckpt/lora_v2 --extra data/val_v2.jsonl
modal volume get extract-runs baseline_runs_ckpt_lora_v2.json runs/lora_v2.json
python score.py runs/lora_v2.json
python listacc.py runs/lora_v2.json

# 4. Optional: API baseline and the accuracy-vs-cost chart
OPENROUTER_API_KEY=... python api_eval.py openai/gpt-6-luna --reasoning none
python score.py runs/api_openai_gpt-6-luna_none.json
python plot_cost.py

# 5. Optional: real held-out receipts and the two-pass statement run
python build_testsets.py
modal volume put extract-runs data/real/sroie.jsonl /real/sroie.jsonl
modal volume put extract-runs data/real/cord.jsonl /real/cord.jsonl
modal run baseline_modal.py --models /runs/ckpt/lora_v3 --extra real/sroie.jsonl,real/cord.jsonl --n-latency 40
modal run hybrid_modal.py --model /runs/ckpt/lora_v3 --base-run runs/lora_v3.json

# 6. Optional: the v4s smoke run (varied date formats, receipts, CORD train split), continued from v3
python build_real_train.py
python build_data.py v4s receipt=450 invoice=120 statement=120 email=100 call=100 payslip=60 \
    --vary-formats --add data/train_cord.jsonl=300 --base 5500000
modal volume put extract-runs data/train_v4s.jsonl /data/train_v4s.jsonl
modal run train_modal.py::main --run-name lora_v4s --train-file data/train_v4s.jsonl --epochs 1 --lr 3e-5 \
    --init /runs/ckpt/lora_v3
modal run baseline_modal.py --models /runs/ckpt/lora_v4s --extra real/sroie.jsonl,real/cord.jsonl --n-latency 20
```

## Repository Layout

```
gen/                Synthetic document + ground-truth generators (common.py builds schemas)
build_data.py       Seeded train/validation JSONL builder
download_data.py    Downloads the 130-record evaluation set into data/
train_modal.py      LoRA SFT, weight merge, MTP tensor restoration, and key verification
baseline_modal.py   vLLM inference runner (zero-shot and fine-tuned checkpoints)
score.py            SOB scorer wrapper with error-category breakdown
listacc.py          List vs. scalar field accuracy evaluation on synthetic validation sets
upload_modal.py     Checkpoint uploader for Hugging Face Hub
api_eval.py         Same eval through OpenRouter (API baselines, reported cost)
plot_cost.py        Builds assets/accuracy_vs_cost.png from eval/*/summary.json
hybrid_modal.py     Two-pass statement extraction: model lists rows, code computes the figures
build_real_train.py Training records from the CORD v2 train split (test duplicates removed)
build_testsets.py   Builds the real held-out receipt test sets (SROIE, CORD) into data/real/
spawn.py, poll.py   Detached Modal job launcher and status poller
sob/                SOB scorer (evaluate.py, MIT license, from JigsawStack/sob)
experiments/        RESULTS.md (run log, one row per run) and ROADMAP.md (planned ablations)
```

## Known Limitations & Roadmap

* **Text-only inputs today:** "Image" and "audio" reflect dataset splits (OCR text and transcripts); real OCR and ASR stages are not yet integrated.
* **Synthetic validation bias:** Held-out synthetic splits share generators with training data, making the 130-record benchmark the primary indicator of generalization.
* **Statement arithmetic & meeting evaluation gaps:** Bank statement totals remain at 61.5%, and meeting transcripts score 15.6%, largely due to exact-match scoring against free-text paraphrases. One long meeting transcript still produces a repeating list that hits the 2,048-token cap.

**Planned next steps:**

* Render synthetic documents to images and run real OCR to model OCR noise.
* Incorporate verifiable ground truth from public datasets (e.g., CORD, SROIE, DocILE, AMI).
* Add adversarial/unseen layouts and targeted hard negatives for statement aggregations (near-duplicate rows, look-alike transactions, and multi-aggregate queries over a single statement).
