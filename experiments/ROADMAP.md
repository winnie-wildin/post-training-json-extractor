# Roadmap

Goal: a small, fast, general-purpose JSON extractor that runs locally (one GPU or a laptop) and holds up on public
benchmarks, long documents and schemas it has never seen.

Everything happens on `main`. The experiments run as parallel Modal jobs against the `sft-v3` anchor, and each one
gets a run ID and a row in `RESULTS.md`. Shared code (generators, eval, serving) changes through short-lived
branches merged quickly. I use `git worktree` only when I'm editing code in two places at the same time.

## Phase 0: harness (done)
- Latency is now measured on every record (p50 / p95 / p99 / max), not 20.
- `score.py` prints per-category value EM and token F1, and writes `eval/<model>/summary.json`.
- Training writes `run_config.json` next to each checkpoint.
- `RESULTS.md` is the single results log.

## Phase 0.5: API baselines and cost (done: GLM-5.2, GPT-6 Luna, GPT-6.2 Sol; see RESULTS.md and the README chart)
Answer "why not just call an API?" on the same 130 records and the same scorer.
- **Baselines**: one cheap API tier (a mini/flash-class model or GLM 5.2) and one frontier model, both in their native
  structured-output / JSON-schema mode.
- **Cost per 1,000 documents**, a new column next to latency.
  - API models: measured input and output tokens × list price.
  - Self-hosted models: GPU $/hour × measured batch throughput on one RTX PRO 6000. State the GPU price used.
- **Accuracy vs cost chart**: every model is a point, with latency shown as point size or label. It goes near the top of
  the README. If a frontier model is more accurate, the result is stated as a share of frontier accuracy at a given
  cost and latency.
- It's inference only, so the API calls for 130 records cost little.

## Phase 1: a real held-out test set (receipts done: SROIE + CORD via `build_testsets.py`; meetings pending)
The current 130 records are the only non-synthetic evaluation. A second, real, out-of-distribution test set is
needed before the data-mixture results mean anything.
- Candidates: SROIE (receipt OCR text plus company / date / address / total), CORD (receipt OCR plus line items and
  totals), and AMI (real meetings with human summaries and action items).
- Fix the schemas and labels for these test sets once, and never train on them.
- First finding: v3 is worse than the base model on SROIE (54.3 vs 80.5 EM) because it rewrites every date to ISO
  despite "exactly as printed". Synthetic training data must vary date-format instructions. **Fixed in `sft-v4s`**:
  SROIE 54.3 → 82.6 EM (dates 5% → 98%) without training on SROIE.
- AMI is not used yet: the main eval's 15 meetings already come from AMI, so a meeting test set needs a different
  source (or AMI meetings that are provably not in the eval).
- Limitation: there's no public dataset of real Indian bank statements with labels. Statement aggregation will keep
  being measured on the 35 evaluation statements plus synthetic data.

## Phase 2: parallel axes (each is its own run family)

### Axis A: data mixture
Hypothesis: real documents help with OCR noise and unusual formatting, while synthetic data helps with arithmetic
and rare layouts.
- Same base model, recipe, step count and evaluation for every run. Only the data mix changes.
- Runs: `mix-synth` (100% synthetic), `mix-real` (100% real), and `mix-70-30`.
- Use the train splits of SROIE and CORD and AMI meetings with code-normalised labels. Keep only labels that can be
  checked (totals equal the sum of line items, dates parse, and so on).

### Axis B: RL with verifiable rewards (GRPO on top of `sft-v3`)
Hypothesis: SFT teaches the format, while a reward on exact values pushes the many-row aggregates.
- Go/no-go first: sample 8 answers per prompt from `sft-v3` at temperature 1 on statement aggregates. If the
  rewards in a group are all the same, GRPO gets no signal from it, so measure how often groups differ.
- Reward = mean leaf exact match. For list fields, use row F1, not recall, which is gamed by listing every row. A
  schema-valid gate is kept only as a safety check, since guided decoding already forces valid JSON. The checks are
  the generators' own Python ground truth.
- Log the share of all-same groups, truncation rate, output length, and sampler-vs-trainer KL. Rollout cap = 2,048,
  same as evaluation.
- Train on generated statements and invoices with fresh seeds. The 130-record evaluation set is never a reward source.
- Watch for reward hacking: report evaluation accuracy, not just reward curves.
- Smoke test first: Qwen3.5's hybrid attention under TRL plus vLLM rollouts must load, generate and update on a tiny
  batch before any long run.

### Axis C: inference contract
Hypothesis: the model is good at finding rows and bad at adding them up, so let code do the adding up.
- `infer-single`: the current single JSON pass (baseline).
- `infer-evidence`: an extra schema field listing the matching rows, generated before the total. Guided decoding
  generates fields in schema order, so the list acts as a scratchpad inside the JSON.
- `infer-hybrid`: the model extracts normalised rows, and Python computes the totals. **Done**: statements 61.5 → 71.3,
  but 58.6 s per statement. The limit is now dropped rows in pass 1 (see RESULTS.md). Next: per-page row extraction
  in parallel, and a dropped-row check.
- Report accuracy and p95 latency for each. Note that evidence and hybrid change the output contract, so they are a
  production comparison, not a drop-in replacement for the benchmark setting.

## Smaller fixes (any time)
- Runaway list on long meetings: add training examples where long transcripts get short lists, and test a small
  `repetition_penalty`. Track p99 latency to confirm it's fixed.
- Meetings: token F1 is only 28.5%, so the low score is not just strict matching penalising correct paraphrases.
  First look at the wrong answers by hand. Add an LLM judge only if a gap between exact match and meaning remains.

## Phase 3: generalisation and usability
- **Broader documents and schemas.** Today's generators cover five business document types. Add verified distilled
  data over many public document types (receipts, forms, resumes, contracts, reports). Keep only labels that pass code
  checks: values appear in the source, totals add up, dates parse.
- **Public benchmarks.** Evaluate on SOB (evaluation only), CORD, SROIE and DocILE alongside the 130-record set, with
  same-size and larger open models as baselines on the same harness.
- **Long context.** A stress test at 4k / 8k / 16k / 32k input tokens, tracking accuracy, latency and runaway rate.
- **Model size.** The same pipeline at 2B and 4B, with an accuracy-vs-latency comparison.
- **Image input.** Train the vision path so a document image goes straight to JSON, without a separate OCR step.
- **Packaging.**
  - Model card with a copy-paste vLLM command (MTP on).
  - Outlines and Pydantic examples.
  - GGUF builds with their accuracy measured.
  - A hosted demo that highlights where each value came from in the document.

## Order
1. ~~Phase 0.5: API baselines, cost per 1k documents, accuracy-vs-cost chart.~~ Done.
2. ~~Axis C `infer-hybrid` on bank statements.~~ Done (+9.8 on statements, slow). Per-page rows next.
3. ~~Phase 1 receipt test sets.~~ Done. ~~Fix the date-format regression in the next data mix.~~ Done in `sft-v4s`.
   Next: the full v4 run (from the base or v2, bigger mix) to check the smoke result holds at full scale.
4. Axis B smoke test, then Axis A, running in parallel on Modal.
5. Phase 3: public benchmarks and the long-context test first (inference only), then distilled data, 2B/4B training
   and packaging.
6. Any cleanup into a modular `training/` / `evaluation/` layout once an RL training script exists.
