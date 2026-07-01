"""tests/test_project2.py — Content Moderation"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import pandas as pd
from data_utils import generate_dataset, save_dataset


def test_dataset_shape():
    df = generate_dataset(n_samples=1000)
    assert len(df) == 1000
    assert "text" in df.columns
    assert "label" in df.columns


def test_label_binary():
    df = generate_dataset(n_samples=500)
    assert set(df["label"].unique()).issubset({0, 1})


def test_toxic_ratio_approx():
    df = generate_dataset(n_samples=5000, toxic_ratio=0.3)
    ratio = df["label"].mean()
    assert 0.25 < ratio < 0.35, f"Toxic ratio {ratio:.2f} out of expected range"


def test_no_empty_texts():
    df = generate_dataset(n_samples=500)
    assert df["text"].str.len().min() > 0


def test_save_dataset_splits(tmp_path):
    df = generate_dataset(n_samples=200)
    train, val, test = save_dataset(df, out_dir=str(tmp_path))
    assert len(train) + len(val) + len(test) == len(df)
    assert len(train) > len(val)
    assert len(train) > len(test)


def test_split_stratified(tmp_path):
    """Label distribution should be preserved across splits."""
    df = generate_dataset(n_samples=1000, toxic_ratio=0.3)
    train, val, test = save_dataset(df, out_dir=str(tmp_path))
    for split in [train, val, test]:
        ratio = split["label"].mean()
        assert 0.20 < ratio < 0.40, f"Stratification off: ratio={ratio:.2f}"
