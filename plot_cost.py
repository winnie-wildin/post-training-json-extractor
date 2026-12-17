"""Accuracy vs cost per 1,000 documents for every scored run -> assets/accuracy_vs_cost.png

Accuracy is the unweighted mean of text / image / audio leaf value accuracy from score.py's summary.json.
Cost:
- API runs: the per-request cost OpenRouter reported.
- Self-hosted runs: batch throughput on one RTX PRO 6000 at Modal's list price. When a run also scored
  synthetic records, its batch time is split by token share (input tokens + 4x output tokens) to estimate
  the 130-record time. This assumes a fully used GPU; an idle or lightly loaded server costs more per document.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GPU_PER_SEC = 0.000942  # Modal RTX PRO 6000, USD per second (modal.com/pricing, Dec 2026)
HERE = Path(__file__).parent

# (run file, label, group). Groups: 0 = this repo's fine-tuned models, 1 = open models zero-shot, 2 = APIs.
RUNS = [
    ("lora_v3", "Qwen3.5-4B + LoRA v3", 0),
    ("lora_2b", "Qwen3.5-2B + LoRA", 0),
    ("baseline_Qwen_Qwen3.5-4B", "Qwen3.5-4B", 1),
    ("baseline_Qwen_Qwen3-8B", "Qwen3-8B", 1),
    ("baseline_nvidia_NVIDIA-Nemotron-Nano-9B-v2", "Nemotron-Nano-9B-v2", 1),
    ("baseline_numind_NuExtract-2.0-8B", "NuExtract-2.0-8B", 1),
    ("api_z-ai_glm-5.2_none", "GLM-5.2", 2),
    ("api_openai_gpt-6-luna_none", "GPT-6 Luna", 2),
    ("api_openai_gpt-6.2-sol", "GPT-6.2 Sol (reasoning)", 2),
]
GROUPS = ["Fine-tuned here (self-hosted)", "Open models, zero-shot (self-hosted)", "API models"]
COLORS = ["#257de0", "#f47230", "#00b894"]  # default categorical slots 1-3 (validated all-pairs)


def point(stem):
    run = json.loads((HERE / "runs" / f"{stem}.json").read_text())
    slug = run["model_id"].replace("/", "_")
    summ = json.loads((HERE / "eval" / slug / "summary.json").read_text())
    acc = sum(summ["modality"][m]["leaf_value_em"] for m in ("text", "image", "audio")) / 3 * 100
    ev = [r for r in run["results"] if not r["record_id"].startswith("syn-")]
    if "cost" in ev[0]:
        cost = sum(r["cost"] or 0 for r in ev) / len(ev) * 1000
    else:
        tok = lambda r: r["in_tok"] + 4 * r["out_tok"]
        sec = run["batch_s"] * sum(tok(r) for r in ev) / sum(tok(r) for r in run["results"])
        cost = sec / len(ev) * 1000 * GPU_PER_SEC
    return acc, cost, summ["latency"]["p50"]


def main():
    pts = [(label, g, *point(stem)) for stem, label, g in RUNS]
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=160)
    ax.grid(True, color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for g, name in enumerate(GROUPS):
        xs = [c for _, gg, a, c, _ in pts if gg == g]
        ys = [a for _, gg, a, c, _ in pts if gg == g]
        ax.scatter(xs, ys, s=90, color=COLORS[g], edgecolor="white", linewidth=2, label=name, zorder=3)
    # Hand-placed offsets where points sit close together.
    nudge = {"Qwen3.5-4B + LoRA v3": (0, -18, "center"), "GPT-6 Luna": (0, 10, "center"),
             "GLM-5.2": (8, -4, "left"), "GPT-6.2 Sol (reasoning)": (-8, -16, "right")}
    for label, g, acc, cost, p50 in pts:
        dx, dy, ha = nudge.get(label, (8, -4, "left"))
        ax.annotate(f"{label}  ·  {p50:.2f} s", (cost, acc), xytext=(dx, dy), ha=ha,
                    textcoords="offset points", fontsize=9.5, color="#191919")
    ax.set_xscale("log")
    ax.set_xlabel("Cost per 1,000 documents (USD, log scale)")
    ax.set_ylabel("Mean value accuracy, text / image / audio (%)")
    ax.set_title("Accuracy vs cost on the 130-record eval set (labels show median latency)",
                 loc="left", fontsize=12, color="#191919")
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    ax.set_xlim(0.05, 60)
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30])
    ax.set_xticklabels(["$0.10", "$0.30", "$1", "$3", "$10", "$30"])
    fig.text(0.01, 0.01, "Self-hosted: one RTX PRO 6000 at $3.39/h, full-GPU batch throughput.\n"
             "API: OpenRouter-reported cost; latency measured with 8 concurrent requests over the network.",
             fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = HERE / "assets" / "accuracy_vs_cost.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    for label, g, acc, cost, p50 in sorted(pts, key=lambda p: -p[2]):
        print(f"{label:28s} acc {acc:5.1f}  ${cost:6.2f}/1k  p50 {p50:.2f}s")
    print("->", out)


if __name__ == "__main__":
    main()
