"""Select source material for the private Colab demonstration.

Three held-out AllSides test articles, one per class, that both demo models
(RoBERTa and the embedded logistic regression) classify correctly. The corpus
has no separate headlines, so the first sentence serves as the title and the
next ~220 words as the body.
"""
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analysis

FILES = ["Left Data/Left Data/2397_0.txt",      # Ivanka Trump's convention speech on equal pay
         "Center Data/Center Data/847_0.txt",   # Missouri sues China over the coronavirus
         "Right Data/Right Data/3505_0.txt"]    # Trump and border wall funding
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“])")


def post(raw, words=220):
    """Split a corpus file into a one-sentence title and a body ending on a full sentence."""
    sentences = SENTENCE.split(" ".join(raw.split()))
    body = " ".join(" ".join(sentences[1:]).split()[:words])
    return [sentences[0], body[:body.rfind(".") + 1]]


def extract():
    with zipfile.ZipFile(analysis.DATA / "corpus.zip") as archive:
        return [post(archive.read(name).decode("utf-8", "replace")) for name in FILES]


if __name__ == "__main__":
    path = ROOT / "logs/demo/posts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(extract(), ensure_ascii=False), encoding="utf8")
