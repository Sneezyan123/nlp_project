"""Does a model score well only on test articles that resemble training articles?

Run after analysis.py (and transformer.py, if used). For every predictions file it recomputes macro-F1 on two subsets:
  - test articles with no "sibling" file in training (same class folder and number, e.g. 1000_0.txt and 1000_1.txt);
  - test articles whose most similar training article has TF-IDF cosine similarity below 0.5.
Writes results/overlap_check.csv.
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

import analysis


def sibling_key(file):
    return re.sub(r"_\d+(?: \(\d+\))?\.txt$", "", file)


def main():
    corpus = analysis.training_data()
    train, test = analysis.split(corpus)
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2).fit(train.text)
    x_train, x_test = vectorizer.transform(train.text), vectorizer.transform(test.text)
    similarity = np.concatenate([(x_test[i:i + 500] @ x_train.T).max(axis=1).toarray().ravel()
                                 for i in range(0, x_test.shape[0], 500)])
    test = test.assign(similarity=similarity, sibling=test.file.map(sibling_key).isin(set(train.file.map(sibling_key))))
    test = test.set_index("file")

    files = {analysis.MAIN_MODEL: analysis.OUT / "test_predictions.csv"}
    for path in sorted(analysis.OUT.glob("transformer_*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if not run.get("limit"):
            files[run["run"]] = path.with_name(path.stem + "_predictions.csv")
    rows = []
    for name, path in files.items():
        saved = pd.read_csv(path).set_index("file")
        if not saved.index.is_unique or len(saved) != len(test) or not saved.label.reindex(test.index).equals(test.label):
            raise ValueError(f"{path} does not match the current test split")
        predicted = saved.predicted.reindex(test.index)
        subsets = {"all": test.index, "no sibling in training": test.index[~test.sibling],
                   "max cosine < 0.5": test.index[test.similarity < .5]}
        for subset, index in subsets.items():
            rows.append(dict(model=name, subset=subset, n=len(index),
                             macro_f1=f1_score(test.label[index], predicted[index], average="macro")))
    table = pd.DataFrame(rows)
    table.to_csv(analysis.OUT / "overlap_check.csv", index=False)
    print(table.pivot(index="model", columns="subset", values="macro_f1").round(3).to_string())


if __name__ == "__main__":
    main()
