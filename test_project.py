"""Run with python -m unittest. Uses checked-in results, no downloads or GPU."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

import analysis
import annotation
import newsroom
import paired_evaluation as paired
from grouped_cv import groups_for


class ProcessingTests(unittest.TestCase):
    def test_corpus_modes_and_duplicates(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(analysis, "DATA", Path(folder)):
            with zipfile.ZipFile(Path(folder) / "corpus.zip", "w") as archive:
                for i, (label, body) in enumerate([
                    ("Left", "brief"), ("Left", "conflict " * 50), ("Right", "conflict " * 50),
                    ("Center", "2020 " + "long " * 400), ("Center", "2021 " + "long " * 400),
                ]):
                    archive.writestr(f"{label} Data/{i}_0.txt", body)
            corpus = analysis.training_data()
            self.assertEqual(corpus.label.tolist(), ["Center"])
            self.assertEqual(len(corpus.text.iloc[0].split()), 350)
            self.assertEqual(len(analysis.training_data(analysis.raw_features)), 2)
            full = analysis.training_data(full_text=True)
            self.assertEqual(full.id.tolist(), corpus.id.tolist())
            self.assertEqual(len(full.text.iloc[0].split()), 400)

    def test_preprocessing(self):
        text = "NEWYou can now listen to Fox News articles! 2022 Story Highlights CNN “Senate” — vote"
        self.assertEqual(analysis.features(text), '! "Senate" - vote')
        self.assertIn("2022", analysis.raw_features(text))

    def test_group_numbers(self):
        files = pd.Series(["Left Data/1000_1 (2).txt", "Center Data/1000_0.txt"])
        self.assertEqual(groups_for(files).tolist(), ["1000", "1000"])
        with self.assertRaises(ValueError):
            groups_for(pd.Series(["Left Data/no_number.txt"]))

    def test_confidence_threshold_and_missing_score(self):
        data = pd.DataFrame(dict(outlet=["a", "a", "b"], year=2016, Left=[.6, .1, .3],
                                 Center=[.2, .2, .4], Right=[.2, .7, .3], score=[-.4, .6, 0]))
        panel = analysis.outlet_panel(data)
        self.assertEqual(panel.loc[("a", 2016), "coverage"], .5)
        self.assertEqual(panel.loc[("a", 2016), "score_confident"], .6)
        self.assertTrue(pd.isna(panel.loc[("b", 2016), "score_confident"]))

    def test_annotations_require_complete_matching_ids(self):
        sample = pd.DataFrame(dict(id=["a", "b", "c"], Left=[1,0,0], Center=[0,1,0], Right=[0,0,1]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.csv"
            for invalid in ("", "invalid", "Left\na,Right"):
                path.write_text(f"id,label\nc,Right\nb,Center\na,{invalid}\n")
                with self.assertRaises(ValueError):
                    annotation.labels_for(path, sample)
            path.write_text("id,label\nc,Right\nb,Center\na,Left\n")
            a = annotation.labels_for(path, sample)
            result = annotation.evaluate(sample, a, a)
            self.assertEqual(result["kappa"], 1)
            self.assertEqual(result["f1_agreed_only"], 1)


class ResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = analysis.OUT
        cls.metrics = json.loads((cls.out / "metrics.json").read_text(encoding="utf-8"))
        json.dumps(cls.metrics, allow_nan=False)

    def test_predictions_and_overlap(self):
        test = pd.read_csv(self.out / "test_predictions.csv").set_index("file")
        self.assertTrue(test.index.is_unique)
        self.assertEqual(len(test), self.metrics["test"])
        overlap = pd.read_csv(self.out / "overlap_check.csv").set_index(["model", "subset"])
        for m in [self.metrics] + [json.loads(p.read_text(encoding="utf-8"))
                                    for p in self.out.glob("transformer_*.json")]:
            if m.get("limit"):
                continue
            key = m.get("run", m["model"])
            pred = test
            if "run" in m:
                pred = pd.read_csv(self.out / f"transformer_{key}_predictions.csv").set_index("file")
                pd.testing.assert_series_equal(test.label.sort_index(), pred.label.sort_index())
            self.assertEqual(confusion_matrix(pred.label, pred.predicted, labels=analysis.LABELS).tolist(),
                             m["matrix"])
            f1 = f1_score(pred.label, pred.predicted, average="macro")
            self.assertAlmostEqual(f1, m["macro_f1"])
            self.assertAlmostEqual(f1, overlap.loc[(key, "all"), "macro_f1"])

    def test_articles_and_aggregates(self):
        news = pd.read_csv(self.out / "articles.csv.gz")
        self.assertEqual(len(news), self.metrics["n_news"])
        self.assertFalse(news.duplicated(["outlet", "id"]).any())
        np.testing.assert_allclose(news[analysis.LABELS].sum(axis=1), 1)
        np.testing.assert_allclose(news.Right - news.Left, news.score, atol=1e-12)
        panel = pd.read_csv(self.out / "outlet_october.csv").set_index(["outlet", "year"])
        pd.testing.assert_frame_equal(analysis.outlet_panel(news), panel)
        sample = annotation.sample_articles(news)
        self.assertEqual(sample.id.nunique(), 150)
        self.assertTrue(sample.groupby(["outlet", "year"]).size().eq(6).all())

    def test_state_statistics(self):
        states = analysis.state_correlations(pd.read_csv(self.out / "state_votes.csv"))
        for k, row in states.items():
            for key, value in row.items():
                self.assertAlmostEqual(value, self.metrics["states"][str(k)][key])

    def test_grouped_evaluation(self):
        folds = pd.read_csv(self.out / "grouped_cv.csv")
        self.assertEqual(folds.fold.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(folds.test.sum(), self.metrics["n_corpus"])
        self.assertTrue((folds.train + folds.test).eq(self.metrics["n_corpus"]).all())
        self.assertTrue(folds.C.eq(self.metrics["C"]).all())

    def test_long_context_pairs(self):
        truth = pd.read_csv(self.out / "test_predictions.csv").set_index("file")
        for name in ["ModernBERT-base", "gte-modernbert-base"]:
            base = self.out / "long_context" / name
            df = paired.align(pd.read_csv(base.with_suffix(".csv")), truth)
            summary = json.loads(base.with_suffix(".paired.json").read_text())
            short = df.tokens_capped <= 512
            self.assertTrue((df.loc[short, "pred_512"] == df.loc[short, "pred_1024"]).all())
            for key, rows in [("all", df), ("over_512", df[~short])]:
                result = paired.paired(rows.label, rows.pred_512, rows.pred_1024)
                for metric in ["n", "delta", "gained", "lost", "macro_f1_before", "macro_f1_after"]:
                    self.assertAlmostEqual(result[metric], summary[key][metric])
                np.testing.assert_allclose(result["delta_ci"], summary[key]["delta_ci"], atol=.002)

    def test_full_modernbert_comparison(self):
        root = self.out / "modern_full"
        report = json.loads((root / "metrics.json").read_text())
        base = json.loads((self.out / "transformer_roberta-base_cleaned.json").read_text())
        for key in ("train", "dev", "test", "epochs", "effective_batch", "lr", "max_length"):
            self.assertEqual(report[key], base[key])
        self.assertEqual(report["best_epoch"], 1 + np.argmax(report["dev_macro_f1"]))
        self.assertTrue(report["frozen_word_embeddings"] and base["frozen_embeddings"])
        self.assertGreater(report["trainable"], 90_000_000)
        reference = pd.read_csv(self.out / "transformer_roberta-base_cleaned_predictions.csv").set_index("file")
        experiments = [paired.align(pd.read_csv(root / name), reference)
                       for name in ("predictions.csv", "full512.csv", "full1024.csv")]
        for run in experiments:
            prob = run[paired.PROBS].to_numpy()
            self.assertTrue((prob >= 0).all())
            np.testing.assert_allclose(prob.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_array_equal(np.array(analysis.LABELS)[prob.argmax(axis=1)], run.predicted)
        main, short, long = experiments
        np.testing.assert_array_equal(report["matrix"], confusion_matrix(main.label, main.predicted, labels=analysis.LABELS))
        self.assertAlmostEqual(report["macro_f1"], f1_score(main.label, main.predicted, average="macro"))
        for old, new, summary in [(reference, main, report["vs_roberta"]), (short, long, report["context"]["all"])]:
            pair = paired.paired(old.label, old.predicted, new.predicted)
            for metric in ("n", "gained", "lost", "delta", "macro_f1_before", "macro_f1_after", "mcnemar_p"):
                self.assertAlmostEqual(summary[metric], pair[metric])
            np.testing.assert_allclose(summary["delta_ci"], pair["delta_ci"], atol=.002)

    def test_ensemble(self):
        saved = pd.read_csv(self.out / "ensemble_predictions.csv").set_index("file")
        models = [paired.align(pd.read_csv(p), saved)
                  for p in sorted(self.out.glob("transformer_*-base_cleaned_predictions.csv"))
                  if p.name.startswith(("transformer_roberta-base_", "transformer_distilroberta-base_"))]
        result = paired.ensemble(*models)
        pd.testing.assert_frame_equal(saved, result)
        m = json.loads((self.out / "ensemble.json").read_text())
        self.assertAlmostEqual(f1_score(result.label, result.predicted, average="macro"), m["macro_f1"])

    def test_newsroom_temporal_split(self):
        self.assertEqual(newsroom.clean_title("A court blocks the new policy | TheHill"), "A court blocks the new policy")
        news = newsroom.unique_titles(pd.read_csv(self.out / "articles.csv.gz"))
        self.assertFalse(news.headline.str.contains(newsroom.SOURCE).any())
        base = self.out / "newsroom"
        m = json.loads((base / "publisher.json").read_text())
        test = pd.read_csv(base / "heldout.csv")
        self.assertEqual(set(test.id), set(news.loc[news.year == 2019, "id"]))
        self.assertEqual(len(test), m["test"])
        self.assertEqual(news.loc[news.outlet.isin(m["classes"]) & news.year.lt(2019)].shape[0], m["train"])
        cm = confusion_matrix(test.outlet, test.predicted_outlet, labels=m["classes"])
        self.assertEqual(cm.tolist(), m["characters"]["matrix"])
        self.assertAlmostEqual((cm.diagonal()/cm.sum(1)).mean(), m["characters"]["balanced_accuracy"])

    def test_matched_pairs(self):
        base = self.out / "newsroom"
        pairs = pd.read_csv(base / "pairs.csv")
        self.assertTrue(pd.concat([pairs.id_a, pairs.id_b]).is_unique)
        self.assertTrue(pairs.outlet_a.ne(pairs.outlet_b).all())
        np.testing.assert_allclose(pairs.gap, (pairs.score_a-pairs.score_b).abs(), atol=1e-12)
        news = pd.read_csv(self.out / "articles.csv.gz").drop_duplicates("id", keep=False).set_index("id")
        for side in ["a", "b"]:
            data = news.loc[pairs["id_"+side]]
            self.assertEqual(data.date.tolist(), pairs.date.tolist())
            self.assertEqual(data.outlet.tolist(), pairs["outlet_"+side].tolist())
            np.testing.assert_allclose(data.score, pairs["score_"+side], atol=1e-12)
        for row in json.loads((base / "matching.json").read_text()):
            matches = pairs[pairs.cosine >= row["threshold"]]
            self.assertEqual(len(matches), row["n"])
            self.assertAlmostEqual(matches.gap.mean(), row["matched"])
        review = pd.read_csv(base / "pair_review.csv")
        self.assertEqual(len(review.merge(pairs, on=["id_a", "id_b"])), 40)


if __name__ == "__main__":
    unittest.main()
