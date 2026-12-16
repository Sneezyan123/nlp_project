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


if __name__ == "__main__":
    unittest.main()
