"""
data_utils.py
Generates synthetic social media posts with toxicity labels for DistilBERT fine-tuning.
"""

import random
import json
import os
import pandas as pd
from typing import Tuple


# Vocabulary pools for synthetic post generation
TOXIC_TEMPLATES = [
    "You are absolutely {insult} and should {action}.",
    "I hate {target} so much, they are all {insult}.",
    "This {target} is {insult}, nobody wants them here.",
    "Stop {action} you {insult} loser.",
    "Everyone knows {target} people are {insult}.",
]
BENIGN_TEMPLATES = [
    "Just had a great {noun} with my {relation}!",
    "Can anyone recommend a good {noun} near {place}?",
    "Loving this {noun}, totally recommend it!",
    "The weather in {place} is amazing today.",
    "Working on a new {noun} project, so excited!",
    "Happy {day}! Hope everyone has a wonderful day.",
    "Just finished reading an amazing book about {noun}.",
    "Anyone else watching {noun} tonight?",
]

INSULTS = ["terrible", "awful", "disgusting", "worthless", "pathetic"]
ACTIONS = ["disappear", "leave forever", "stop talking", "go away"]
TARGETS = ["those people", "that group", "those folks", "that community"]
NOUNS = ["coffee", "movie", "project", "book", "trip", "meal", "idea"]
RELATIONS = ["friend", "family", "colleague", "partner"]
PLACES = ["NYC", "London", "Tokyo", "Paris", "Sydney"]
DAYS = ["Monday", "Friday", "weekend"]


def _fill(template: str) -> str:
    return template.format(
        insult=random.choice(INSULTS),
        action=random.choice(ACTIONS),
        target=random.choice(TARGETS),
        noun=random.choice(NOUNS),
        relation=random.choice(RELATIONS),
        place=random.choice(PLACES),
        day=random.choice(DAYS),
    )


def generate_dataset(
    n_samples: int = 200_000,
    toxic_ratio: float = 0.30,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate n_samples synthetic posts with binary toxicity labels.

    Returns DataFrame with columns: text, label (0=benign, 1=toxic)
    """
    random.seed(seed)
    n_toxic = int(n_samples * toxic_ratio)
    n_benign = n_samples - n_toxic

    toxic_posts = [(_fill(random.choice(TOXIC_TEMPLATES)), 1) for _ in range(n_toxic)]
    benign_posts = [(_fill(random.choice(BENIGN_TEMPLATES)), 0) for _ in range(n_benign)]

    records = toxic_posts + benign_posts
    random.shuffle(records)

    df = pd.DataFrame(records, columns=["text", "label"])
    return df


def save_dataset(df: pd.DataFrame, out_dir: str = "data"):
    os.makedirs(out_dir, exist_ok=True)
    from sklearn.model_selection import train_test_split
    train, temp = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp["label"], random_state=42)

    train.to_csv(f"{out_dir}/train.csv", index=False)
    val.to_csv(f"{out_dir}/val.csv", index=False)
    test.to_csv(f"{out_dir}/test.csv", index=False)

    stats = {
        "total": len(df),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "toxic_ratio": float(df["label"].mean()),
    }
    with open(f"{out_dir}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Dataset saved → {out_dir}/")
    print(f"  Train: {len(train):,}  Val: {len(val):,}  Test: {len(test):,}")
    return train, val, test


if __name__ == "__main__":
    df = generate_dataset(n_samples=200_000)
    save_dataset(df)
