"""Tests unitaires des modules automl/ (hors interface Streamlit)."""
import json

import numpy as np
import pandas as pd
import pytest

from automl.data_loader import DataLoader
from automl.preprocessing import Preprocessor
from automl.evaluation import ModelEvaluator


@pytest.fixture
def sample_csv(tmp_path):
    df = pd.DataFrame({
        "age": [25, 30, 35, 40, 45, 50, 55, 60] * 5,
        "score": [10.5, 20.0, 15.5, 30.0, 25.0, 40.0, 35.5, 50.0] * 5,
        "target": [0, 1, 0, 1, 0, 1, 0, 1] * 5,
    })
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


class TestDataLoader:
    def test_load_csv(self, sample_csv):
        df = DataLoader().load_file(sample_csv)
        assert list(df.columns) == ["age", "score", "target"]
        assert len(df) == 40

    def test_unsupported_format(self, tmp_path):
        bad = tmp_path / "data.txt"
        bad.write_text("hello")
        with pytest.raises(ValueError, match="Format non support"):
            DataLoader().load_file(str(bad))

    def test_file_too_large(self, sample_csv, tmp_path):
        with pytest.raises(ValueError, match="trop volumineux"):
            DataLoader(max_size_mb=0.000001).load_file(sample_csv)

    def test_load_json_list(self, tmp_path):
        path = tmp_path / "data.json"
        path.write_text(json.dumps([{"a": 1, "b": 2}, {"a": 3, "b": 4}]))
        df = DataLoader().load_file(str(path))
        assert list(df.columns) == ["a", "b"]
        assert len(df) == 2


class TestPreprocessor:
    def test_prepare_data_splits_target(self):
        df = pd.DataFrame({"x1": [1, 2, 3], "x2": [4, 5, 6], "y": [0, 1, 0]})
        X, y = Preprocessor().prepare_data(df, "y")
        assert list(X.columns) == ["x1", "x2"]
        assert list(y) == [0, 1, 0]

    def test_split_data_shapes(self):
        rng = np.random.RandomState(42)
        X = rng.rand(100, 4)
        y = pd.Series(rng.randint(0, 2, 100))
        Xtr, Xte, ytr, yte = Preprocessor(test_size=0.25).split_data(X, y)
        assert Xtr.shape[0] + Xte.shape[0] == 100
        assert Xtr.shape[1] == Xte.shape[1] == 4
        assert len(ytr) + len(yte) == 100

    def test_split_data_stratified_balanced(self):
        rng = np.random.RandomState(0)
        X = rng.rand(200, 3)
        y = pd.Series([0] * 100 + [1] * 100)
        _, _, ytr, yte = Preprocessor(test_size=0.2).split_data(X, y)
        assert abs(ytr.mean() - 0.5) < 0.15
        assert abs(yte.mean() - 0.5) < 0.15


class TestModelEvaluator:
    def test_evaluate_classifier(self):
        from sklearn.dummy import DummyClassifier

        rng = np.random.RandomState(42)
        Xtr = rng.rand(80, 5)
        Xte = rng.rand(20, 5)
        ytr = pd.Series(rng.randint(0, 2, 80))
        yte = pd.Series(rng.randint(0, 2, 20))

        model = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
        result = ModelEvaluator(task_type="classification").evaluate_model(
            model, Xtr, ytr, Xte, yte
        )
        assert "train_metrics" in result
        assert "test_metrics" in result
        assert "overfitting" in result
        assert result["test_metrics"]  # non vide
