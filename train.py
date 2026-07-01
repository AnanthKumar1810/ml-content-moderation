"""
train.py
Fine-tunes DistilBERT on 200K social media posts for toxicity detection.

Usage:
    python train.py --epochs 3 --batch_size 32 --export_onnx
"""

import argparse
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_utils import generate_dataset, save_dataset
from model import ToxicityClassifier


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n_samples", type=int, default=200_000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--export_onnx", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    print("🛡️  Content Moderation — DistilBERT Fine-tuning Pipeline")

    # Data
    print(f"\n[1/3] Generating {args.n_samples:,} synthetic posts …")
    df = generate_dataset(n_samples=args.n_samples)
    train_df, val_df, test_df = save_dataset(df)

    # Train
    print("\n[2/3] Fine-tuning DistilBERT …")
    classifier = ToxicityClassifier()
    classifier.fit(train_df, val_df, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    # Export
    if args.export_onnx:
        print("\n[3/3] Exporting ONNX model …")
        classifier.export_onnx()
    else:
        print("\n[3/3] Skipping ONNX export (use --export_onnx flag).")

    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()
