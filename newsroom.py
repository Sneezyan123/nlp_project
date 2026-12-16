"""Matched headlines and temporal publisher identification. Run in the project Colab."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

SOURCE = re.compile(r"\b(?:CNN|CNBC|Vox|Politico|The\s*Hill|The New York Times|NYTimes|Fox News)\b", re.I)
TRAILER = re.compile(r"\s*(?:\|| - | — )\s*(?:CNN.*|The\s*Hill|Vox|POLITICO|The New York Times|CNBC.*|Fox News)\s*$", re.I)


def clean_title(text):
    return " ".join(SOURCE.sub(" ", TRAILER.sub("", text)).strip(" |–-").split())


def unique_titles(data):
    data = data.copy()
    data["headline"] = data.title.map(clean_title)
    key = data.headline.str.lower().str.replace(r"[\W_]+", " ", regex=True).str.strip()
    return data[~key.duplicated(keep=False) & key.str.split().str.len().ge(5) &
                ~data.id.duplicated(keep=False)].reset_index(drop=True)


def identify(data, out):
    # Use exactly the outlets that occur in all four Octobers.
    dates = data.groupby("outlet").year.nunique()
    labels = sorted(dates[dates.eq(4)].index)
    train = data[data.year.lt(2019) & data.outlet.isin(labels)]
    test = data[data.year.eq(2019) & data.outlet.isin(labels)]
    result = {"classes": labels, "train": len(train), "test": len(test), "chance": 1/len(labels)}
    for mode, options in [("words", dict(ngram_range=(1, 2))),
                          ("characters", dict(analyzer="char", ngram_range=(3, 5)))]:
        v = TfidfVectorizer(min_df=4, max_features=80000, sublinear_tf=True, **options)
        model = LogisticRegression(C=3, class_weight="balanced", max_iter=700, random_state=42)
        model.fit(v.fit_transform(train.headline), train.outlet)
        p = model.predict(v.transform(test.headline))
        result[mode] = dict(balanced_accuracy=balanced_accuracy_score(test.outlet, p),
                            macro_f1=f1_score(test.outlet, p, average="macro"),
                            matrix=confusion_matrix(test.outlet, p, labels=labels).tolist())
        if mode == "characters":
            data.loc[test.index, "predicted_outlet"] = p
    (out / "publisher.json").write_text(json.dumps(result, indent=2))
    print("PUBLISHER", result, flush=True)
    return result


def find_pairs(data, embeddings, floor=.70):
    """Mutual first choices between different outlets. Use each article at most once."""
    rows = []
    for date, part in data.groupby("date"):
        ids = part.index.to_numpy()
        if part.outlet.nunique() < 2:
            continue
        sim = embeddings[ids] @ embeddings[ids].T
        outlets = part.outlet.to_numpy()
        sim[outlets[:, None] == outlets[None, :]] = -1
        top = sim.argmax(1)
        for i, j in enumerate(top):
            if j <= i or top[j] != i or sim[i, j] < floor:
                continue
            a, b = sorted([ids[i], ids[j]], key=lambda k: data.at[k, "outlet"])
            rows.append(dict(date=date, a=a, b=b, cosine=float(sim[i, j])))
    pairs = pd.DataFrame(rows)
    if pairs.empty:
        raise ValueError("No reciprocal matches")
    for col in ["a", "b"]:
        for key in ["outlet", "score", "headline", "id", "predicted_outlet"]:
            pairs[f"{key}_{col}"] = data.loc[pairs[col], key].to_numpy()
    pairs["gap"] = abs(pairs.score_a-pairs.score_b)
    return pairs.sort_values("cosine", ascending=False).reset_index(drop=True)


def compare(data, pairs, floor):
    """Same date and outlet mix. Null reference averages all possible cross-outlet pairs."""
    sample = pairs[pairs.cosine >= floor].copy()
    groups = {(date, outlet): group.score.to_numpy() for (date, outlet), group in data.groupby(["date", "outlet"])}
    cache = {}
    for date, l, r in sample[["date", "outlet_a", "outlet_b"]].drop_duplicates().itertuples(index=False):
        cache[date, l, r] = np.abs(groups[date, l][:, None] - groups[date, r][None, :]).mean()
    sample["reference"] = [cache[row.date, row.outlet_a, row.outlet_b] for row in sample.itertuples()]
    delta = sample.gap-sample.reference
    # Resample whole dates to retain within-day dependence between pairs.
    per_day = delta.groupby(sample.date).agg(["sum", "size"])
    index = np.random.default_rng(42).integers(len(per_day), size=(5000, len(per_day)))
    bootstrap = per_day["sum"].to_numpy()[index].sum(1)/per_day["size"].to_numpy()[index].sum(1)
    return dict(threshold=floor, n=len(sample), days=len(per_day), matched=sample.gap.mean(),
                reference=sample.reference.mean(), delta=delta.mean(),
                ci=np.quantile(bootstrap, [.025, .975]).tolist())


def study(data, embeddings, out):
    pairs = find_pairs(data, embeddings)
    report = [compare(data, pairs, f) for f in (.70, .75, .80, .85) if pairs.cosine.ge(f).any()]
    pairs.drop(columns=["a", "b"]).to_csv(out / "pairs.csv", index=False)
    (out / "matching.json").write_text(json.dumps(report, indent=2))
    print("MATCHED", report, flush=True)
    print(pairs[["date","outlet_a","headline_a","outlet_b","headline_b","cosine"]].head(8).to_string(index=False))


def encode(data):
    import torch
    from transformers import AutoTokenizer, AutoModel
    opts = dict(revision="e7f32e3c00f91d699e8c43b53106206bcc72bb22")
    name = "Alibaba-NLP/gte-modernbert-base"
    tok = AutoTokenizer.from_pretrained(name, **opts)
    model = AutoModel.from_pretrained(name, **opts, attn_implementation="sdpa").cuda().eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(data), 96):
            encoded = tok(data.headline.iloc[start:start+96].tolist(), padding=True,
                          truncation=True, max_length=128, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                hidden = model(**encoded).last_hidden_state[:, 0].float()
            vectors.append(torch.nn.functional.normalize(hidden, dim=1).cpu().numpy())
    return np.vstack(vectors)


def run_newsroom():
    out = Path("results/newsroom")
    out.mkdir(exist_ok=True, parents=True)
    data = unique_titles(pd.read_csv("results/articles.csv.gz"))
    if data.headline.str.contains(SOURCE).any():
        raise ValueError("Publisher names remain in headlines")
    variants = {
        "tag": data.headline.where(data.outlet != "The Hill", data.headline+" | TheHill"),
        "plain": data.headline.str.replace(r"[^a-zA-Z0-9 ]+", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip(),
        "clean": data.headline,
    }
    reports = {}
    for mode, headlines in variants.items():
        subset = data.assign(headline=headlines)
        reports[mode] = identify(subset, out)
        if mode == "clean":
            data = subset
    (out / "variants.json").write_text(json.dumps(reports, indent=2))
    data.loc[data.year == 2019, ["id", "outlet", "predicted_outlet"]].to_csv(out / "heldout.csv", index=False)
    study(data, encode(data), out)
    pairs = pd.read_csv(out / "pairs.csv")
    yearly = [dict(year=year, **compare(data, group, .75))
              for year, group in pairs[pairs.cosine >= .75].groupby(pairs.date.str[:4])]
    (out / "by_year.json").write_text(json.dumps(yearly, indent=2))


if __name__ == "__main__":
    run_newsroom()
