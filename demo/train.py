"""Train the article classifier in Colab and export non-executable model data."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits


def train():
    data = pd.read_csv("train.csv", keep_default_na=False)
    weights = {}
    with threadpool_limits(1):
        name, analyzer, ngram, minimum, maximum, c, steps = "article", "word", (1, 2), 3, 200000, 30, 3000
        subset = data[data.task == name]
        fit, test = subset[subset.split == "train"], subset[subset.split == "test"]
        print(name, len(fit), len(test), flush=True)
        vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=minimum,
                              max_features=maximum, sublinear_tf=True)
        model = LogisticRegression(C=c, class_weight="balanced", random_state=42, max_iter=steps)
        model.fit(vec.fit_transform(fit.text), fit.label)
        pred = model.predict(vec.transform(test.text))
        print("macro-F1", f1_score(test.label, pred, average="macro"),
              "balanced accuracy", balanced_accuracy_score(test.label, pred),
              "changed", int((test.expected != pred).sum()), flush=True)
        print("Agreement", (test.expected == pred).mean(), flush=True)
        terms = vec.get_feature_names_out().tolist()
        for k, a in dict(terms=np.frombuffer("\n".join(terms).encode(), dtype="uint8"),
                         coef=model.coef_.astype("float32"), idf=vec.idf_.astype("float32"),
                         bias=model.intercept_, classes=np.array(model.classes_.tolist(), dtype=str)).items():
            weights[name + "_" + k] = a
    np.savez_compressed("news-demo.npz", **weights)
    print("Weights", Path("news-demo.npz").stat().st_size, flush=True)


if __name__ == "__main__":
    train()
