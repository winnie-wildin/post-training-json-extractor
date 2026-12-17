# Results log

Every run is scored by the same harness (`baseline_modal.py` for inference, `score.py` for metrics) on the same
130-record evaluation set. Each row changes one thing against the row it compares to. Newest rows go at the bottom.

Columns:
- `text / image / audio`: SOB leaf value accuracy (difficulty-weighted).
- `stmt` and `meeting`: per-record mean leaf value EM from `score.py`'s category table.
- `meeting F1`: per-record value token F1, the secondary metric for free-text fields.
- Latency: single sequential requests on one RTX PRO 6000 with vLLM 0.34. `p95` is only listed when measured over enough requests.
  API rows (`api-*`) were measured with 8 concurrent requests over the network.
- `$/1k docs`: self-hosted = full-batch GPU time at $3.39/h (RTX PRO 6000 on Modal), split by each record's token share; API = OpenRouter-reported cost. MTP does not change batched throughput (130 records: ~33 s vs 36 s), so `sft-v2-mtp2` costs the same as `sft-v2`.

| Run ID | Compared to | Data | Method | text | image | audio | stmt | meeting EM / F1 | p50 | p95 | $/1k docs | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `zs-qwen3.5-4b` | - | - | zero-shot | 71.5 | 51.2 | 38.9 | 38.9 | - | 1.29 s | - | $0.26 | anchor for all SFT runs |
| `zs-qwen3-8b` | zs-qwen3.5-4b | - | zero-shot | 65.0 | 47.6 | 34.8 | - | - | 2.19 s | - | $0.53 | bigger, worse |
| `zs-nemotron-9b` | zs-qwen3.5-4b | - | zero-shot | 60.1 | 46.6 | 33.3 | - | - | 2.29 s | - | $0.40 | |
| `zs-nuextract-8b` | zs-qwen3.5-4b | - | zero-shot | 45.7 | 40.9 | 30.5 | - | - | 1.62 s | - | $0.33 | mostly wrongly-null answers |
| `sft-v1` | zs-qwen3.5-4b | 1k synth | LoRA SFT, 2 ep | 86.5 | 66.5 | 48.6 | 55.7 | - | 1.09 s | - | - | copying ~100%, row aggregates 0-8% |
| `sft-v2` | sft-v1 | 3.5k synth, 40% list fields | LoRA SFT, 2 ep | 89.9 | 72.5 | 47.7 | 60.0 | - | 1.11 s | - | - | synthetic statement list acc 57 → 74 |
| `sft-v2-mtp2` | sft-v2 | same | + MTP spec decoding (2 tokens) | 89.9 | 72.3 | 47.3 | - | - | 0.59 s | - | - | serving change only |
| `sft-2b` | sft-v3 | v2 + v3 data | Qwen3.5-2B, LoRA SFT, 1 ep | 78.3 | 66.7 | 38.5 | 56.9 | - | 0.55 s | - | $0.10 | ~8 pts worse than 4B |
| `sft-v3` | sft-v2 | + 1.7k (payslips, statements, replay) | continue from v2, 1 ep, lr 5e-5 | 90.1 | 73.9 | 48.0 | 61.5 | 14.0 / 28.5 | 1.16 s | 14.75 s (n=20) | $0.24 | **current anchor**; p95 is the one runaway meeting |
| `api-glm-5.2` | sft-v3 | - | API, no reasoning, strict JSON schema | 89.5 | 68.4 | 55.1 | 54.2 | 24.0 / 45.9 | 1.40 s | - | $3.56 | OpenRouter, 8 concurrent |
| `api-gpt-6-luna` | sft-v3 | - | API, no reasoning, strict JSON schema | 89.4 | 71.6 | 52.2 | 58.0 | 17.5 / 38.2 | 1.57 s | - | $0.70 | level with v3 on mean accuracy |
| `api-gpt-6.2-sol` | sft-v3 | - | API, default reasoning | 100 | 96.7 | 56.4 | 95.8 | 17.3 / 33.1 | 4.75 s | 18.28 s | $17.96 | reasoning solves statement totals |
| `sft-v4s` | sft-v3 | 1.25k: 450 synth receipts, 300 CORD train, 500 regenerated docs; date-format instructions varied | continue from v3, 1 ep, lr 3e-5 (12 min train) | 90.4 | 74.3 | 48.5 | 62.7 | 16.3 / 31.5 | - | - | - | smoke run for v4; no regression on the main eval |
| `infer-hybrid` | sft-v3 | - | v3, pass 1 lists rows, code computes figures, pass 2 fills schema (statements only) | 90.1 | 78.8 | 48.0 | 71.3 | 14.0 / 28.5 | 58.6 s (statements) | 67.0 s (n=4) | ~$5.3 per 1k statements | +9.8 on statements; pass 1 writes ~7.6k tokens per statement |

`infer-hybrid` notes (`hybrid_modal.py`):
- Of the 280 computed statement fields, pass 2 copied the code-computed figure correctly in all but 5. The other 112
  errors were already wrong in the figure sheet, so the limit is now pass-1 row extraction, not arithmetic.
- The balance check repaired ~27 rows per statement (mostly the debit/credit side). It cannot see a dropped or merged
  row: the repair folds that amount into the neighbouring row, which keeps the balance chain intact but breaks counts
  and per-category sums (non-UPI debits 9%, ATM totals 11-38%).
- Latency is the cost: 58.6 s median per statement on one GPU, because the whole table is generated as JSON
  (~7.6k output tokens). Next: extract rows per page in parallel, and flag dropped rows by comparing the row count
  with the printed date lines.

## Real held-out test sets (Phase 1)

Built by `build_testsets.py` from public datasets, using each dataset's own OCR text lines (text-only, like the main
eval). Never used for training. Scores are per-record mean leaf value EM / value token F1 from `score.py`.

- `sroie`: SROIE 2019 test split, 347 scanned receipts (Malaysia). Fields: company, date (as printed), address, total.
  The address labels have inconsistent spacing around commas, so address EM understates both models; token F1 is the
  fairer number there.
- `cord`: CORD v2 test split, 100 receipts (Indonesia). Fields: item lines (name, quantity, price), subtotal, tax,
  service charge, total, cash, change.

| Run ID | Compared to | sroie EM / F1 | cord EM / F1 | p50 | Notes |
|---|---|---|---|---|---|
| `real-zs-qwen3.5-4b` | - | 80.5 / 95.6 | 63.3 / 63.5 | 0.71 s | anchor |
| `real-sft-v3` | real-zs-qwen3.5-4b | 54.3 / 89.1 | 76.3 / 74.9 | 0.63 s | better on item lines, worse on SROIE |
| `real-sft-v4s` | real-sft-v3 | 82.6 / 95.1 | 88.2 / 86.2 | 0.62 s | SROIE never trained on; CORD train split (deduplicated) was |

SROIE per field (exact match), v3 vs base: company 88 vs 86, **date 5 vs 97**, address 43 vs 50, total 81 vs 89.
- v3 rewrites every date to ISO (`15/01/2019` → `2019-01-15`) even though the schema says "exactly as printed", and
  sometimes reads it as month/day. Every date in the synthetic training data was ISO, so the model learned to ignore
  date-format instructions. Fix: vary date-format instructions in the training schemas (as printed / ISO / other).
- v3 sometimes returns the cash tendered instead of the total. The training receipts/invoices rarely carry a
  cash/change block next to the total.

SROIE per field (exact match), v4s vs v3 vs base: company 89 / 88 / 86, **date 98 / 5 / 97**, address 48 / 43 / 50,
**total 95 / 81 / 89**.
- `sft-v4s` changes the data, not the method. Date fields in its training schemas ask for ISO (~45%), "exactly as
  printed" (~25%) or a named pattern such as DD/MM/YY (~25%), and the answer follows the request
  (`gen/common.py`, `--vary-formats`). Synthetic receipts (`gen/receipt.py`) put the total next to subtotal, tax,
  rounding, cash tendered and change. 300 records come from the CORD v2 *train* split (`build_real_train.py`).
- SROIE's train split was deliberately not used, so the SROIE gain is transfer to an unseen receipt source: the model
  now follows the requested date format instead of a format prior. It is also above the zero-shot base (82.6 vs 80.5).
- CORD is no longer a fully out-of-distribution test for v4s, because its train split was in the mix. 22 train
  receipts that were exact or near copies (>80% word overlap) of test receipts were removed first.
- The main eval did not regress (every date field there asks for ISO): 90.4 / 74.3 / 48.5 vs 90.1 / 73.9 / 48.0.
