"""
model.py
DistilBERT fine-tuned for binary toxicity classification with ONNX export.
"""

import os
import torch
import torch.nn as nn
import numpy as np
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Dict
import pandas as pd
import json


# ──────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────
class ToxicityDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int = 128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


# ──────────────────────────────────────────────────────────────────────
# Trainer
# ──────────────────────────────────────────────────────────────────────
class ToxicityClassifier:
    """
    DistilBERT fine-tuned on 200K labelled social media posts.
    Target: 91% precision at <50ms inference latency (via ONNX).
    """

    MODEL_NAME = "distilbert-base-uncased"

    def __init__(self, num_labels: int = 2, max_len: int = 128, device: str = None):
        self.max_len = max_len
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(self.MODEL_NAME)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            self.MODEL_NAME, num_labels=num_labels
        ).to(self.device)
        print(f"Model loaded on {self.device}")

    def _make_loader(self, df: pd.DataFrame, batch_size: int, shuffle: bool) -> DataLoader:
        ds = ToxicityDataset(
            df["text"].tolist(), df["label"].tolist(), self.tokenizer, self.max_len
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        epochs: int = 3,
        batch_size: int = 32,
        lr: float = 2e-5,
        warmup_ratio: float = 0.1,
    ):
        train_loader = self._make_loader(train_df, batch_size, shuffle=True)
        val_loader = self._make_loader(val_df, batch_size, shuffle=False)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(total_steps * warmup_ratio), total_steps
        )

        best_val_f1 = 0.0
        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss = 0.0
            for batch in train_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss = outputs.loss
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                total_loss += loss.item()

            metrics = self._evaluate(val_loader)
            print(
                f"Epoch {epoch}/{epochs} | loss={total_loss/len(train_loader):.4f} "
                f"| val_acc={metrics['accuracy']:.4f} | val_f1={metrics['f1']:.4f} "
                f"| val_precision={metrics['precision']:.4f}"
            )
            if metrics["f1"] > best_val_f1:
                best_val_f1 = metrics["f1"]
                self.model.save_pretrained("models/best_checkpoint")
                self.tokenizer.save_pretrained("models/best_checkpoint")
        return self

    def _evaluate(self, loader: DataLoader) -> Dict[str, float]:
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        self.model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                preds.extend(outputs.logits.argmax(-1).cpu().numpy())
                trues.extend(batch["labels"].cpu().numpy())
        return {
            "accuracy": accuracy_score(trues, preds),
            "f1": f1_score(trues, preds, average="binary"),
            "precision": precision_score(trues, preds, average="binary"),
            "recall": recall_score(trues, preds, average="binary"),
        }

    def predict(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Return binary predictions."""
        self.model.eval()
        all_preds = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i: i + batch_size]
            enc = self.tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=self.max_len,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
            all_preds.extend(logits.argmax(-1).cpu().numpy())
        return np.array(all_preds)

    def export_onnx(self, path: str = "models/toxicity_classifier.onnx"):
        """Export to ONNX for <50ms CPU inference."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        dummy = self.tokenizer(
            ["sample text"], truncation=True, padding="max_length",
            max_length=self.max_len, return_tensors="pt"
        )
        self.model.eval()
        torch.onnx.export(
            self.model,
            (dummy["input_ids"].to(self.device), dummy["attention_mask"].to(self.device)),
            path,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch"},
                "attention_mask": {0: "batch"},
                "logits": {0: "batch"},
            },
            opset_version=14,
        )
        print(f"ONNX model exported → {path}")
        return path
