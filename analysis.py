from pathlib import Path
import csv
import gzip
import hashlib
import json
import re
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "results"
OUT.mkdir(exist_ok=True)
LABELS = ["Left", "Center", "Right"]
OUTLETS = ["CNN", "CNBC", "Politico", "The Hill", "The New York Times", "Vox", "Fox News"]
POLITICS = re.compile(r"\b(trump|clinton|democrats?|democratic party|republicans?|gop|white house|congress|senate|presidential)\b", re.I)
# Preprocessing used for the interim results. Kept only for the leakage ablation.
BRANDING = re.compile(r"https?://\S+|\b(?:cnn|cnbc|fox news|politico|the hill|new york times|vox|reuters|associated press|npr|breitbart|hide caption|toggle caption)\b", re.I)
# Scraped pages often glue page furniture to words: "agoCNN", "ImagesImage", "NEWYou", "2021Published".
GLUED = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
# Photo credits such as "Doug Mills/The New York Times" or "Drew Angerer/Getty Images" (case-sensitive).
PHOTO_CREDIT = re.compile(r"\b(?:[A-Z][\w'.-]+ ){1,3}[A-Z][\w'.-]+ ?/ ?(?:Getty|AFP|AP|Reuters|Bloomberg|The New York Times|NYT"
                          r"|Pool|EPA|Shutterstock|Sipa|Landov|Associated Press|The Washington Post)")
# Times such as "5:30 p.m. ET" and then every remaining digit.
NUMBERS = re.compile(r"\d+(?:[:.,]\d+)*\s*(?:[ap]\.?m\.?)?\s*(?:et|edt|est|gmt|utc|pt|pdt)?\b|\d+", re.I)
# Publisher names and page furniture.
# These identify the website rather than the political language of the article.
BOILERPLATE = re.compile(
    r"https?://\S+|pic\.twitter\.com/\S+|\S+@\S+\.\w+|\S+\.html?\b"
    r"|\b(?:(?:new )?(?:you )?can now listen to (?:fox news )?articles|click here|story highlights|hide caption|toggle caption"
    r"|all rights reserved|image copyright|associated press|ap photo|file photo|sign ?up ?for|contributed to this report"
    r"|follow us|subscribe|newsletters?|inbox|download|pullquote|screen_name|politicalticker|slatest|hillicon valley"
    r"|video\w*transcript\w*|transcript|\w*upfor|click|agence france[- ]presse|nw|tel|fax)\b"
    r"|\b\w*credit\w*\b|\b(?:published|updated)\b|\b(?:images?|photos?|pictures?|captions?|videos?)\b"
    r"|\b(?:cnn|cnbc|fox(?: news)?|politico|the hill|new york times|nyt|vox|reuters|ap|afp|npr|breitbart|huff(?:post)?"
    r"|huffington post|newsmax|washington examiner|daily caller|daily wire|the federalist|national review|cbn"
    r"|wall street journal|wsj|washington post|bbc|cbs|nbc|abc|msnbc|business insider|getty|landov)\b",
    re.I,
)
# Each website's CMS writes quotes and dashes its own way, e.g. " -- " is common in Left and Right texts but rare in Center.
TYPOGRAPHY = [(re.compile(r"[“”„«»]"), '"'), (re.compile(r"[‘’‚`]"), "'"),
              (re.compile(r"\s*(?:--+|[‒-―])\s*"), " - "), (re.compile(r"…"), "..."), (re.compile(r" "), " ")]
PUNCTUATION = re.compile(r"[^\w\s]+")
SEED = 42
MAIN_MODEL = "TF-IDF 1–2-grams + LR"


def words(text):
    return " ".join(text.lower().split())


def letters_only(text):
    """Character models see punctuation spacing and house style; give them letters and spaces only."""
    return " ".join(PUNCTUATION.sub(" ", text.lower()).split())


def features(text, max_words=350):
    """Clean the article and optionally keep only its opening words."""
    text = NUMBERS.sub(" ", PHOTO_CREDIT.sub(" ", GLUED.sub(" ", text)))
    for pattern, replacement in TYPOGRAPHY:
        text = pattern.sub(replacement, text)
    return " ".join(BOILERPLATE.sub(" ", text).split()[:max_words])


def raw_features(text):
    """Interim preprocessing: URLs, twelve outlet names and caption markers only."""
    return " ".join(BRANDING.sub(" ", text).split()[:350])


def fingerprint(text):
    return hashlib.sha256(words(text).encode()).hexdigest()


def training_data(preprocess=None, *, full_text=False):
    """Keep the original 350-word deduplication keys even for longer inputs."""
    if full_text and preprocess is not None:
        raise ValueError("Full articles are available with the final preprocessing only")
    preprocess = preprocess or features
    rows = []
    with zipfile.ZipFile(DATA / "corpus.zip") as archive:
        for file in archive.namelist():
            label = file.split(" ")[0]
            if label in LABELS and file.endswith(".txt"):
                text = archive.read(file).decode("utf-8-sig", "replace")
                body = features(text, max_words=None) if full_text else preprocess(text)
                if len(body.split()) >= 40:
                    key = " ".join(body.split()[:350]) if full_text else body
                    rows.append((fingerprint(key), file, label, body, raw_features(text)))
    frame = pd.DataFrame(rows, columns=["id", "file", "label", "text", "raw"])
    consistent = frame.groupby("id").label.transform("nunique") == 1
    return frame[consistent].drop_duplicates("id").reset_index(drop=True)


def split(corpus):
    """The single stratified 80/20 split shared by every model, including transformer.py."""
    return train_test_split(corpus, test_size=.2, random_state=SEED, stratify=corpus.label)


def news_data(preprocess=None, *, include_raw=False):
    preprocess = preprocess or features
    csv.field_size_limit(20_000_000)
    rows = []
    raw = 0
    for year in range(2016, 2020):
        with gzip.open(DATA / f"oct{year}.csv.gz", "rt", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                raw += 1
                if row["publication"] not in OUTLETS or not row["date"].startswith(f"{year}-10"):
                    continue
                if not POLITICS.search(row["title"]):
                    continue
                body = preprocess(row["article"])
                if len(body.split()) >= 40:
                    record = (year, row["publication"], row["date"][:10], row["title"], row["url"], body, fingerprint(body))
                    rows.append(record + (raw_features(row["article"]),) if include_raw else record)
    columns = ["year","outlet","date","title","url","text","id"]
    frame = pd.DataFrame(rows, columns=columns + (["raw"] if include_raw else []))
    return frame.drop_duplicates(["outlet","id"]).copy(), raw


def evaluate(truth, predicted, resamples=1000):
    """Accuracy, macro-F1 with a 95% bootstrap interval over test articles, per-class F1 and the matrix."""
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    rng = np.random.default_rng(SEED)
    draws = [f1_score(truth[i], predicted[i], average="macro")
             for i in rng.integers(0, len(truth), (resamples, len(truth)))]
    per_class = f1_score(truth, predicted, labels=LABELS, average=None)
    return dict(accuracy=accuracy_score(truth, predicted), macro_f1=f1_score(truth, predicted, average="macro"),
                ci_low=float(np.percentile(draws, 2.5)), ci_high=float(np.percentile(draws, 97.5)),
                **{f"f1_{label.lower()}": float(v) for label, v in zip(LABELS, per_class)},
                matrix=confusion_matrix(truth, predicted, labels=LABELS).tolist())


def linear_models():
    """Name, text column, vectorizer, classifier and the C values searched by cross-validation."""
    words_ = dict(min_df=3, max_features=40000, sublinear_tf=True, stop_words="english")
    bigrams = dict(min_df=3, max_features=200000, sublinear_tf=True, ngram_range=(1, 2))
    chars = dict(min_df=3, max_features=300000, sublinear_tf=True, analyzer="char_wb", ngram_range=(2, 5),
                 preprocessor=letters_only, dtype=np.float32)
    lr = lambda: LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)
    svm = lambda: LinearSVC(class_weight="balanced", random_state=SEED)
    return [
        ("TF-IDF words + LR, interim preprocessing", "raw", words_, lr, [1.0]),
        ("TF-IDF words + LR", "text", words_, lr, [0.3, 1, 3, 10]),
        (MAIN_MODEL, "text", bigrams, lr, [3, 10, 30, 100]),
        ("TF-IDF 1–2-grams + linear SVM", "text", bigrams, svm, [0.1, 0.3, 1, 3]),
        ("TF-IDF letter 2–5-grams + linear SVM", "text", chars, svm, [0.1, 0.3, 1, 3]),
    ]


def compare_models(train, test):
    """Fit every linear model on the same split. C is chosen by 3-fold macro-F1 on the training part.

    The vectorizer is fitted once on the whole training part before the search, so the folds share
    one vocabulary. The test part is used only once per model."""
    rows, fitted = [], {}
    folds = StratifiedKFold(3, shuffle=True, random_state=SEED)
    for name, column, vectorizer, classifier, grid in linear_models():
        start = time.time()
        tfidf = TfidfVectorizer(**vectorizer)
        x_train = tfidf.fit_transform(train[column])
        search = GridSearchCV(classifier(), {"C": grid}, scoring="f1_macro", cv=folds, n_jobs=4)
        search.fit(x_train, train.label)
        predicted = search.best_estimator_.predict(tfidf.transform(test[column]))
        rows.append(dict(model=name, text="interim" if column == "raw" else "cleaned", C=search.best_params_["C"],
                         features=x_train.shape[1], seconds=round(time.time() - start), **evaluate(test.label, predicted)))
        fitted[name] = (tfidf, search.best_estimator_, predicted)
        print(f"{name:40s} macro-F1 {rows[-1]['macro_f1']:.3f}  C={rows[-1]['C']}")
    majority = [train.label.mode()[0]] * len(test)
    rows.insert(0, dict(model="Always predict the majority class", text="—", **evaluate(test.label, majority)))
    return pd.DataFrame(rows), fitted


def top_features(tfidf, model, n=25):
    vocabulary = np.array(tfidf.get_feature_names_out())
    return pd.DataFrame({label: vocabulary[np.argsort(-model.coef_[i])[:n]]
                         for i, label in enumerate(model.classes_)})[LABELS]


def state_analysis(news):
    votes = pd.read_csv(DATA / "votes2016.csv")
    # Prefer the full compound name in e.g. West Virginia.
    pattern = re.compile(r"\b(?:" + "|".join(sorted(votes.state, key=len, reverse=True)) + r")\b", re.I)
    states = []
    for row in news[news.year.eq(2016)].itertuples():
        names = {name.title() for name in pattern.findall(row.title + " " + row.text)}
        if len(names) == 1:
            state = names.pop()
            if state not in {"Washington","New York","Georgia","District Of Columbia"}:
                states.append((state, row.score))
    frame = pd.DataFrame(states, columns=["state","score"]).groupby("state").score.agg(["size","mean"])
    frame = votes.merge(frame, on="state")
    frame["r_share"] = frame.trump / (frame.trump + frame.clinton)
    frame.to_csv(OUT / "state_votes.csv", index=False)
    return state_correlations(frame)


def state_correlations(frame):
    results = {}
    for cutoff in [5, 10, 20]:
        selected = frame[frame["size"] >= cutoff]
        rho, p = None, None
        if len(selected) > 2 and selected["mean"].nunique() > 1 and selected.r_share.nunique() > 1:
            rho, p = spearmanr(selected["mean"], selected.r_share)
        results[cutoff] = {"states":len(selected), "articles":int(selected["size"].sum()), "rho":rho, "p_value":p}
    return results


def outlet_panel(news):
    confident = news[LABELS].max(axis=1) > .6
    return news.assign(confident=confident, selected=news.score.where(confident)).groupby(
        ["outlet", "year"]
    ).agg(n=("score", "size"), score=("score", "mean"), left=("Left", "mean"),
          center=("Center", "mean"), right=("Right", "mean"), n_confident=("confident", "sum"),
          coverage=("confident", "mean"), score_confident=("selected", "mean"))


def narrative_counts(news):
    topics = {
        "election": r"\b(?:elect(?:ion|ions|oral)|campaigns?|polls?|polling|ballots?|voters?|voting)\b",
        "impeachment": r"\bimpeach(?:ment|ed|ing)?\b",
        "immigration": r"\b(?:immigra\w*|migrants?|border|asylum)\b",
    }
    flags = {topic: news.title.str.contains(pattern, case=False, regex=True)
             for topic, pattern in topics.items()}
    news.assign(**flags).groupby(["outlet","year"])[list(topics)].mean().to_csv(OUT / "topic_shares.csv")


def main():
    corpus = training_data()
    train, test = split(corpus)
    comparison, fitted = compare_models(train, test)
    comparison.drop(columns="matrix").to_csv(OUT / "model_comparison.csv", index=False)

    # The best probabilistic linear model scores the historical news: its probabilities and weights can be inspected.
    main_model = MAIN_MODEL
    tfidf, model, predictions = fitted[main_model]
    # Word models before and after cleaning share one feature type, so their strongest words are comparable.
    top_features(*fitted["TF-IDF words + LR"][:2]).to_csv(OUT / "top_features.csv", index=False)
    top_features(*fitted["TF-IDF words + LR, interim preprocessing"][:2]).to_csv(OUT / "top_features_interim.csv", index=False)
    test.assign(predicted=predictions)[["file","label","predicted"]].to_csv(OUT / "test_predictions.csv", index=False)

    news, raw = news_data()
    news = news[~news.id.isin(corpus.id)].copy()
    probabilities = model.predict_proba(tfidf.transform(news.text))
    for i, label in enumerate(model.classes_):
        news[label] = probabilities[:,i]
    news["score"] = news.Right - news.Left
    news.drop(columns="text").to_csv(OUT / "articles.csv.gz", index=False)
    panel = outlet_panel(news)
    narrative_counts(news)
    panel.to_csv(OUT / "outlet_october.csv")
    main_row = comparison.set_index("model").loc[main_model]
    baseline = comparison.iloc[0]
    result = dict(raw_news=raw, n_news=len(news), n_files=sum(1 for _ in zipfile.ZipFile(DATA / "corpus.zip").namelist() if _.endswith(".txt")),
                  n_corpus=len(corpus), counts=corpus.label.value_counts().to_dict(), train=len(train), test=len(test),
                  model=main_model, C=float(main_row.C), accuracy=main_row.accuracy, macro_f1=main_row.macro_f1,
                  macro_f1_ci=[main_row.ci_low, main_row.ci_high],
                  base_accuracy=baseline.accuracy, base_f1=baseline.macro_f1,
                  per_class=classification_report(test.label,predictions,output_dict=True), matrix=main_row.matrix,
                  comparison=comparison.astype(object).where(comparison.notna(), None).to_dict("records"),
                  states=state_analysis(news))
    (OUT / "metrics.json").write_text(json.dumps(result,indent=2,default=float,allow_nan=False),encoding="utf-8")
    print(comparison[["model","text","macro_f1","ci_low","ci_high"]].round(3).to_string(index=False))
    print(panel[["n","score"]].unstack().round(2))


if __name__ == "__main__":
    main()
