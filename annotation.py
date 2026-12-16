"""Prepare a blinded, balanced October sample or evaluate two completed copies."""
import argparse
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

import analysis

DEST = analysis.ROOT / "annotation"


def sample_articles(articles):
    # Choose each text at most once, even for syndicated items.
    unique = articles.sort_values(["outlet", "year", "id"]).drop_duplicates("id")
    sample = unique.groupby(["outlet", "year"]).sample(n=6, random_state=analysis.SEED)
    if len(sample) != 150:
        raise ValueError("Expected 25 outlet-months with six articles each")
    return sample.sample(frac=1, random_state=analysis.SEED).reset_index(drop=True)


def prepare(sample):
    paths = [DEST / f"rater_{r}.csv" for r in ("a", "b")]
    if any(p.exists() for p in paths):
        raise FileExistsError("Back up and move existing rater files before preparing a new sample")
    news, _ = analysis.news_data()
    sample = sample.merge(news[["outlet", "year", "id", "text"]], on=["outlet", "year", "id"],
                          how="left", validate="one_to_one")
    if sample.text.isna().any():
        raise ValueError("Raw archives and article predictions do not match")
    DEST.mkdir(exist_ok=True)
    for path in paths:
        sample[["id", "text"]].assign(label="").to_csv(path, index=False, encoding="utf-8-sig", mode="x")
        print(path)


def labels_for(path, sample):
    labels = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("id").label
    labels = labels.str.strip()
    if not labels.index.is_unique or len(labels) != len(sample) or not labels.index.isin(sample.id).all():
        raise ValueError(f"{path}: unexpected article IDs")
    if not labels.isin(analysis.LABELS).all():
        raise ValueError(f"{path}: fill every label with Left, Center or Right")
    return labels.reindex(sample.id)


def evaluate(sample, a, b):
    prediction = sample.set_index("id")[analysis.LABELS].idxmax(axis=1)
    def macro(labels):
        return f1_score(labels, prediction.loc[labels.index], labels=analysis.LABELS,
                        average="macro", zero_division=0)
    agreed = a[a == b]
    return dict(n=len(sample), agreement=len(agreed) / len(sample),
                kappa=cohen_kappa_score(a, b) if pd.concat([a, b]).nunique() > 1 else None,
                f1_vs_a=macro(a), f1_vs_b=macro(b), n_agreed=len(agreed),
                f1_agreed_only=macro(agreed) if len(agreed) else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    args = parser.parse_args()
    sample = sample_articles(pd.read_csv(analysis.OUT / "articles.csv.gz"))
    if args.action == "prepare":
        prepare(sample)
    else:
        scores = evaluate(sample, labels_for(DEST / "rater_a.csv", sample),
                          labels_for(DEST / "rater_b.csv", sample))
        report = json.dumps(scores, indent=2, allow_nan=False)
        (DEST / "agreement.json").write_text(report, encoding="utf-8")
        print(report)
