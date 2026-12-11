"""Regression tests for project 12 (no original dataset required)."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline


NOTEBOOK = next(Path(__file__).resolve().parents[1].glob("Проект 12*/*.ipynb"))


class ToxicCommentsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]

    def run_cell(self, index, namespace):
        exec(compile("".join(self.cells[index]["source"]), f"cell {index}", "exec"), namespace)

    def features(self):
        # Training contains a rare word that is absent from the resample.
        # Each training document has many distinct words for the 500-component SVD.
        train = np.array([
            f"word{'positive' if i % 2 else 'negative'} " +
            " ".join(f"token{i}_{j}" for j in range(30))
            for i in range(24)
        ])
        ns = {
            "TfidfVectorizer": TfidfVectorizer,
            "stopwords": [],
            "corpus_train_text": train,
            "corpus_train": train.copy(),
            "corpus_train_ups": train[:12].copy(),
            "corpus_valid_text": train[12:16].copy(),
            "corpus_valid": train[12:16].copy(),
            "corpus_test_text": train[16:20].copy(),
            "corpus_test": train[16:20].copy(),
        }
        self.run_cell(34, ns)
        self.run_cell(36, ns)
        return ns

    def test_all_tfidf_matrices_share_vocabulary(self):
        ns = self.features()
        train = ns["corpus_train"]
        for name in ("corpus_train_ups", "corpus_valid", "corpus_test"):
            self.assertEqual(train.shape[1], ns[name].shape[1], name)
        np.testing.assert_allclose(ns["corpus_train_ups"].toarray(), train[:12].toarray())

    def test_svd_uses_one_basis(self):
        ns = self.features()
        ns.update(TruncatedSVD=TruncatedSVD, target_train=np.arange(24) % 2)
        self.run_cell(57, ns)
        np.testing.assert_allclose(ns["corpus_train_ups2"], ns["corpus_train2"][:12], atol=1e-9)

    def test_catboost_uses_original_labels(self):
        ns = {"corpus_train2": object(), "target_train": np.arange(24) % 2}
        model = Mock()
        ns["model_catb"] = model
        self.run_cell(59, ns)
        args, _ = model.fit.call_args
        self.assertIs(args[0], ns["corpus_train2"])
        self.assertIs(args[1], ns["target_train"])

    def test_logistic_grid_search_fits_text_preprocessor_inside_pipeline(self):
        ns = self.features()
        ns.update(Pipeline=Pipeline, LogisticRegression=LogisticRegression,
                  GridSearchCV=GridSearchCV, f1_score=f1_score,
                  target_train=np.arange(24) % 2, target_valid=np.arange(4) % 2)
        self.run_cell(40, ns)
        self.run_cell(42, ns)
        self.assertIsInstance(ns["model_lr"], Pipeline)
        self.assertIs(ns["model_lr"], ns["mdel_lr_gs"].best_estimator_)
        self.run_cell(44, ns)
        self.assertGreaterEqual(ns["f1_lr"], 0.0)

    def test_only_best_validation_model_predicts_on_test(self):
        models = {name: Mock() for name in ("model_lr", "mdel_rfc", "model_lgbmc", "model_catb", "model_cnb")}
        for model in models.values():
            model.predict.return_value = [0, 1]
        ns = dict(models, f1_lr=0.5, f1_rfc=0.6, f1_lgbmc=0.7, f1_catb=0.9, f1_cnb=0.4,
                  corpus_test_text=object(), corpus_test=object(), corpus_test2=object(),
                  target_test=[0, 1], f1_score=f1_score)
        self.run_cell(69, ns)
        models["model_catb"].predict.assert_called_once_with(ns["corpus_test2"])
        for name, model in models.items():
            if name != "model_catb":
                model.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
