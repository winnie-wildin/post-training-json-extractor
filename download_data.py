"""Download the 130-record evaluation set into data/.

score.py expects data/data/test-*.parquet (emails), data/image/train-*.parquet
(invoices and statements) and data/audio/train-*.parquet (calls and meetings).
"""
from huggingface_hub import snapshot_download

snapshot_download("interfaze-ai/system-one-extraction", repo_type="dataset", local_dir="data")
print("saved to data/")
