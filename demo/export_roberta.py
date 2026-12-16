"""Package only the saved best validation weights and offline tokenizer. No inference or training."""
from pathlib import Path
import csv
import json
import zipfile
import hashlib

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def build():
    src = ROOT / "checkpoints/roberta-base_cleaned.pt"
    dst = ROOT / "output/demo/roberta-post.zip"
    cache = Path.home() / ".cache/huggingface/hub/models--roberta-base/snapshots"
    tokenizer = next(cache.glob("*/tokenizer.json"))
    state = torch.load(src, map_location="cpu", mmap=True, weights_only=True)
    assert round(float(state["best"]), 4) == 0.8873
    best = state["best_state"]
    print(list(best)[:12], len(best))
    saved = ROOT / "logs/demo/roberta.safetensors"
    saved.parent.mkdir(parents=True, exist_ok=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(best, saved)
    # Export a small regression check, separate from the interactive examples.
    with (ROOT/"results/transformer_roberta-base_cleaned_predictions.csv").open(encoding="utf8") as rows:
        picks = {}
        for r in csv.DictReader(rows):
            if r["label"]==r["predicted"] and r["label"] not in picks:
                picks[r["label"]] = r
    checks = []
    with zipfile.ZipFile(ROOT/"data/corpus.zip") as z:
        for row in picks.values():
            checks.append([z.read(row["file"]).decode("utf-8-sig","replace")[:20000],
                           [float(row["p_"+k]) for k in ("left", "center", "right")]])
    with zipfile.ZipFile(dst,"w") as z:
        z.write(saved,"model.safetensors")
        z.write(tokenizer, "tokenizer.json")
        z.write(tokenizer.with_name("config.json"), "config.json")
        z.writestr("checks.json", json.dumps(checks))
    with dst.open("rb") as fh:
        print(dst, dst.stat().st_size, hashlib.file_digest(fh, "sha256").hexdigest())


if __name__ == "__main__":
    build()
