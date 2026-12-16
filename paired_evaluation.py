"""Equal-probability RoBERTa ensemble and paired tests on the shared held-out articles."""
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

import analysis

PROBS = [f"p_{label.lower()}" for label in analysis.LABELS]


def paired(labels, before, after, draws=10000):
    """Paired bootstrap of macro-F1 and exact McNemar test of accuracy.

    A multinomial draw over (truth, before, after) triples is equivalent to
    resampling article indices with replacement and keeps both predictions paired.
    """
    y, old, new = [pd.Categorical(col, categories=analysis.LABELS).codes for col in (labels, before, after)]
    if not len(y) or any((x < 0).any() or len(x) != len(y) for x in (y, old, new)):
        raise ValueError("Expected nonempty, paired Left/Center/Right labels")
    counts = np.bincount(9*y + 3*old + new, minlength=27)
    rng = np.random.default_rng(analysis.SEED)
    samples = rng.multinomial(len(y), counts / len(y), size=draws).reshape(-1, 3, 3, 3)

    def macro(cm):
        den = cm.sum(1) + cm.sum(2)
        tp = cm.diagonal(axis1=1, axis2=2)
        return (2 * tp / np.maximum(den, 1)).mean(axis=1)

    delta = macro(samples.sum(2)) - macro(samples.sum(3))
    gained = int(((new == y) & (old != y)).sum())
    lost = int(((new != y) & (old == y)).sum())
    f1 = [f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0) for pred in (old, new)]
    return dict(n=len(y), macro_f1_before=f1[0], macro_f1_after=f1[1], delta=f1[1]-f1[0],
                delta_ci=np.quantile(delta, [.025, .975]).tolist(), resamples=draws,
                changed=int((old != new).sum()), gained=gained, lost=lost,
                mcnemar_p=binomtest(gained, gained+lost).pvalue if gained+lost else 1.)


def align(frame, reference):
    frame = frame.set_index("file")
    if not frame.index.is_unique or len(frame) != len(reference) or not frame.label.reindex(reference.index).equals(reference.label):
        raise ValueError("Predictions must cover the same test files and labels")
    return frame.reindex(reference.index)


def ensemble(first, second):
    for part in [first, second]:
        values = part[PROBS].to_numpy()
        if (values < 0).any() or not np.allclose(values.sum(axis=1), 1, atol=1e-6):
            raise ValueError("Invalid probabilities")
    probs = (first[PROBS] + second[PROBS]) / 2
    guess = np.array(analysis.LABELS)[probs.to_numpy().argmax(axis=1)]
    return first[["label"]].assign(predicted=guess).join(probs)


def main():
    out = analysis.OUT
    reference = pd.read_csv(out / "test_predictions.csv").set_index("file")
    roberta, distil = [align(pd.read_csv(out / f"transformer_{name}_cleaned_predictions.csv"), reference)
                      for name in ("roberta-base", "distilroberta-base")]
    combined = ensemble(roberta, distil)
    combined.to_csv(out / "ensemble_predictions.csv")
    result = analysis.evaluate(combined.label, combined.predicted)
    result["vs_roberta"] = paired(combined.label, roberta.predicted, combined.predicted)
    result["component_disagreements"] = int((roberta.predicted != distil.predicted).sum())
    (out / "ensemble.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(result)
    context = out / "long_context"
    for path in sorted(context.glob("*.csv")):
        df = align(pd.read_csv(path), reference)
        long_only = df[df.tokens_capped > 512]
        if (df.loc[df.tokens_capped <= 512, "pred_512"] != df.loc[df.tokens_capped <= 512, "pred_1024"]).any():
            raise ValueError("Inconsistent predictions for identical inputs")
        comparisons = {name: paired(d.label, d.pred_512, d.pred_1024)
                       for name, d in [("all", df), ("over_512", long_only)]}
        path.with_suffix(".paired.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
        print(path.stem, comparisons)


if __name__ == "__main__":
    main()
