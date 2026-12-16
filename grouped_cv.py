"""Evaluate the fixed cleaned regression with disjoint filename groups."""
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import analysis


def groups_for(files):
    # The number may cover several events (e.g. 1000). Keep the whole group
    # together, including copies with '(2)' and articles from other classes.
    groups = files.str.extract(r"/(\d+)_\d+", expand=False)
    if groups.isna().any():
        raise ValueError("Unexpected corpus filename without a numeric group")
    return groups


def evaluate_groups(corpus, c):
    _, column, options, classifier, _ = next(
        config for config in analysis.linear_models() if config[0] == analysis.MAIN_MODEL
    )
    groups = groups_for(corpus.file)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=analysis.SEED)
    for fold, (train, test) in enumerate(folds.split(corpus, corpus.label, groups), 1):
        if set(groups.iloc[train]).intersection(groups.iloc[test]):
            raise ValueError("A group occurs on both sides of the split")
        vec = TfidfVectorizer(**options)
        model = classifier().set_params(C=c)
        model.fit(vec.fit_transform(corpus[column].iloc[train]), corpus.label.iloc[train])
        pred = model.predict(vec.transform(corpus[column].iloc[test]))
        score = f1_score(corpus.label.iloc[test], pred, average="macro", labels=analysis.LABELS)
        print(f"Fold {fold}: macro-F1 {score:.4f}", flush=True)
        yield dict(fold=fold, C=c, train=len(train), test=len(test),
                   test_groups=groups.iloc[test].nunique(), macro_f1=score)
        del vec, model


if __name__ == "__main__":
    metrics = json.loads((analysis.OUT / "metrics.json").read_text(encoding="utf-8"))
    if metrics["model"] != analysis.MAIN_MODEL:
        raise ValueError("Run analysis.py first to select C for the main model")
    table = pd.DataFrame(evaluate_groups(analysis.training_data(), metrics["C"]))
    table.to_csv(analysis.OUT / "grouped_cv.csv", index=False)
    print(f"Mean {table.macro_f1.mean():.4f}, SD {table.macro_f1.std(ddof=0):.4f}")
