# Results log

Every run is scored by the same harness (`baseline_modal.py` for inference, `score.py` for metrics) on the same
130-record evaluation set. Each row changes one thing against the row it compares to. Newest rows go at the bottom.

Columns:
- `text / image / audio`: SOB leaf value accuracy (difficulty-weighted).
- `stmt` and `meeting`: per-record mean leaf value EM from `score.py`'s category table.
- `meeting F1`: per-record value token F1, the secondary metric for free-text fields.
- Latency: single sequential requests on one RTX PRO 6000 with vLLM 0.34. `p95` is only listed when measured over enough requests.

| Run ID | Compared to | Data | Method | text | image | audio | stmt | meeting EM / F1 | p50 | p95 | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `zs-qwen3.5-4b` | - | - | zero-shot | 71.5 | 51.2 | 38.9 | 38.9 | - | 1.29 s | - | anchor for all SFT runs |
| `zs-qwen3-8b` | zs-qwen3.5-4b | - | zero-shot | 65.0 | 47.6 | 34.8 | - | - | 2.19 s | - | bigger, worse |
| `zs-nemotron-9b` | zs-qwen3.5-4b | - | zero-shot | 60.1 | 46.6 | 33.3 | - | - | 2.29 s | - | |
| `zs-nuextract-8b` | zs-qwen3.5-4b | - | zero-shot | 45.7 | 40.9 | 30.5 | - | - | 1.62 s | - | mostly wrongly-null answers |
| `sft-v1` | zs-qwen3.5-4b | 1k synth | LoRA SFT, 2 ep | 86.5 | 66.5 | 48.6 | 55.7 | - | 1.09 s | - | copying ~100%, row aggregates 0-8% |
| `sft-v2` | sft-v1 | 3.5k synth, 40% list fields | LoRA SFT, 2 ep | 89.9 | 72.5 | 47.7 | 60.0 | - | 1.11 s | - | synthetic statement list acc 57 → 74 |
| `sft-v2-mtp2` | sft-v2 | same | + MTP spec decoding (2 tokens) | 89.9 | 72.3 | 47.3 | - | - | 0.59 s | - | serving change only |
| `sft-2b` | sft-v3 | v2 + v3 data | Qwen3.5-2B, LoRA SFT, 1 ep | 78.3 | 66.7 | 38.5 | 56.9 | - | 0.55 s | - | ~8 pts worse than 4B |
| `sft-v3` | sft-v2 | + 1.7k (payslips, statements, replay) | continue from v2, 1 ep, lr 5e-5 | 90.1 | 73.9 | 48.0 | 61.5 | 14.0 / 28.5 | 1.16 s | 14.75 s (n=20) | **current anchor**; p95 is the one runaway meeting |
