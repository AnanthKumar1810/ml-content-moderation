"""
quantize.py
Quantize the ONNX content moderation model to INT8 for 2-4x CPU speedup.

Usage:
    python quantize.py --input models/toxicity_classifier.onnx \
                       --output models/toxicity_classifier_int8.onnx
"""

import argparse
import os
import time


def quantize_model(input_path: str, output_path: str):
    from onnxruntime.quantization import quantize_dynamic, QuantType

    print(f"Quantizing {input_path} → {output_path} (INT8) …")
    t0 = time.time()

    quantize_dynamic(
        model_input=input_path,
        model_output=output_path,
        weight_type=QuantType.QInt8,
        optimize_model=True,
    )

    original_mb = os.path.getsize(input_path) / 1e6
    quantized_mb = os.path.getsize(output_path) / 1e6
    print(f"Done in {time.time()-t0:.1f}s")
    print(f"  FP32 size : {original_mb:.1f} MB")
    print(f"  INT8 size : {quantized_mb:.1f} MB  ({100*(1-quantized_mb/original_mb):.0f}% smaller)")


def benchmark(fp32_path: str, int8_path: str, n_runs: int = 100):
    """Compare FP32 vs INT8 latency."""
    import numpy as np
    import onnxruntime as ort
    from transformers import DistilBertTokenizerFast

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    enc = tokenizer(
        ["Sample text for latency benchmarking."],
        truncation=True, padding="max_length", max_length=128, return_tensors="np"
    )
    inputs = {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
    }

    def run_session(path, label):
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        # Warm up
        for _ in range(5):
            sess.run(["logits"], inputs)
        t0 = time.time()
        for _ in range(n_runs):
            sess.run(["logits"], inputs)
        latency_ms = (time.time() - t0) / n_runs * 1000
        print(f"  {label:<10}: {latency_ms:.2f} ms/sample")
        return latency_ms

    print(f"\n📊 Latency benchmark ({n_runs} runs):")
    lat_fp32 = run_session(fp32_path, "FP32")
    lat_int8 = run_session(int8_path, "INT8")
    print(f"  Speedup   : {lat_fp32/lat_int8:.2f}x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",  default="models/toxicity_classifier.onnx")
    p.add_argument("--output", default="models/toxicity_classifier_int8.onnx")
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()

    quantize_model(args.input, args.output)
    if args.benchmark:
        benchmark(args.input, args.output)
