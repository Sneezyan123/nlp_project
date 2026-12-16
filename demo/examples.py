"""Select source material for the private Colab demonstration."""
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analysis
from newsroom import clean_title

def posts(examples):
    debates, impeachment, pentagon = (examples[k] for k in ("148db7134a", "df1c33d7c1", "08974cacb3"))
    return [
        [debates["title"], debates["text"].split("(CNN)", 1)[1].split("Here are five", 1)[0].strip()],
        [impeachment["title"], impeachment["text"].split(" If they do not", 1)[0].strip()],
        [pentagon["title"], pentagon["text"].split(" Democrats are demanding", 1)[0].strip()],
    ]


def extract():
    ids = {"148db7134a", "df1c33d7c1", "08974cacb3"}
    with gzip.open(analysis.OUT / "articles.csv.gz", "rt", encoding="utf8") as src:
        meta = {r["url"]: r for r in csv.DictReader(src) if r["id"][:10] in ids}
    csv.field_size_limit(20_000_000)
    examples = {}
    for year in (2016, 2019):
        with gzip.open(analysis.DATA / f"oct{year}.csv.gz", "rt", encoding="utf-8-sig") as src:
            for row in csv.DictReader(src):
                m = meta.get(row["url"])
                if not m:
                    continue
                body = row["article"]
                if analysis.fingerprint(analysis.features(body)) != m["id"]:
                    continue
                examples[m["id"][:10]] = dict(text=body, title=clean_title(m["title"]))
                if len(examples) == len(ids):
                    break
    assert set(examples) == ids
    return posts(examples)


if __name__ == "__main__":
    path = ROOT / "logs/demo/posts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(extract(), ensure_ascii=False), encoding="utf8")
