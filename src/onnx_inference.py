"""
onnx_inference.py
Sub-50ms ONNX inference for the content moderation classifier.

Usage:
    python onnx_inference.py --model models/toxicity_classifier.onnx \
        --texts "You are terrible" "Have a great day!"
"""

import time
import argparse
import numpy as np
import onnxruntime as ort
from transformers import DistilBertTokenizerFast
from typing import List, Dict


class ONNXModerationInference:
    """
    ONNX Runtime inference wrapper.
    Achieves <50ms per-sample latency on CPU via quantized INT8 execution.
    """

    def __init__(self, model_path: str, max_len: int = 128):
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4

        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(
            "models/best_checkpoint"
        )
        self.max_len = max_len
        self.labels = ["benign", "toxic"]

    def predict(self, texts: List[str]) -> List[Dict]:
        if isinstance(texts, str) or not all(isinstance(text, str) for text in texts):
            raise TypeError("Pass a list of strings")
        if not texts:
            return []
        enc = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="np",
        )

        t0 = time.perf_counter()
        logits = self.session.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        probs = self._softmax(logits)
        predictions = []
        for i, text in enumerate(texts):
            pred_idx = int(np.argmax(probs[i]))
            predictions.append(
                {
                    "text": text[:80],
                    "label": self.labels[pred_idx],
                    "confidence": float(probs[i][pred_idx]),
                    "latency_ms": round(latency_ms / len(texts), 2),
                }
            )
        return predictions

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/toxicity_classifier.onnx")
    p.add_argument("--texts", nargs="+", default=[
        "You are terrible and should leave.",
        "What a beautiful day! Hope everyone is well.",
        "I hate these people, they are all worthless.",
    ])
    args = p.parse_args()

    classifier = ONNXModerationInference(args.model)
    results = classifier.predict(args.texts)

    print(f"\n{'Text':<50} {'Label':<8} {'Conf':>6} {'ms':>6}")
    print("-" * 75)
    for r in results:
        print(f"{r['text']:<50} {r['label']:<8} {r['confidence']:>6.3f} {r['latency_ms']:>5.1f}ms")


if __name__ == "__main__":
    main()
