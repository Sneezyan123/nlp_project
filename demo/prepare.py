"""Prepare a private training bundle for Google Colab. Does not fit any model."""
from pathlib import Path
import json
import sys
import zipfile
import hashlib

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analysis


def build():
    cache = ROOT / "logs/defence/corpus.csv.gz"
    if cache.exists():
        corpus = pd.read_csv(cache)
        corpus["text"] = corpus.text.map(lambda s: " ".join(s.split()[:350]))
    else:
        corpus = analysis.training_data()
    train, test = analysis.split(corpus)
    ref = pd.read_csv(analysis.OUT / "test_predictions.csv")
    assert ref.file.tolist() == test.file.tolist()
    frames = [train[["text", "label"]].assign(task="article", split="train", expected=""),
              test[["text", "label"]].assign(task="article", split="test", expected=ref.predicted.values)]
    folder = ROOT / "logs/demo"
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / "training.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        z.writestr("train.csv", pd.concat(frames).to_csv(index=False))
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    setup = f"""from google.colab import files
import io, hashlib, zipfile
data = next(iter(files.upload().values()))
assert hashlib.sha256(data).hexdigest() == '{digest}'
with zipfile.ZipFile(io.BytesIO(data)) as z:
    z.extract('train.csv')
del data"""
    code = (ROOT / "demo/train.py").read_text(encoding="utf-8")
    doc = dict(nbformat=4, nbformat_minor=0, metadata={"kernelspec":{"name":"python3","display_name":"Python 3"}},
               cells=[dict(cell_type="markdown",metadata={},source=["# Підготовка моделей для Gradio\nОберіть training.zip із logs/demo. Потрібен лише CPU."])] +
               [dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=c.splitlines(True))
                for c in [setup, code, "files.download('news-demo.npz')"]])
    (folder / "train-demo.ipynb").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf8")
    print(target.stat().st_size)


if __name__ == "__main__":
    build()
