"""Spawn jobs on deployed Modal apps (independent of this laptop). Usage:
  python spawn.py train lora_v2 data/train_v2.jsonl 2
  python spawn.py eval /runs/ckpt/lora_v1 data/val_v2.jsonl
"""
import sys
import modal
kind = sys.argv[1]
if kind == "train":
    f = modal.Function.from_name("extract-train", "train")
    c = f.spawn(sys.argv[2], sys.argv[3], epochs=float(sys.argv[4]), lr=float(sys.argv[5]) if len(sys.argv) > 5 else 1e-4, init=sys.argv[6] if len(sys.argv) > 6 else "")
else:
    f = modal.Function.from_name("extract-eval", "run_model")
    c = f.spawn(sys.argv[2], extra=sys.argv[3] if len(sys.argv) > 3 else "")
print(kind, sys.argv[2], "call_id", c.object_id)
