"""Read the red wine quality data and build a binary classification task."""
import csv
import random
from pathlib import Path

FEATURES = [
    ("fixed acidity", "固定酸度"),
    ("volatile acidity", "挥发性酸度"),
    ("citric acid", "柠檬酸"),
    ("residual sugar", "残糖"),
    ("chlorides", "氯化物"),
    ("free sulfur dioxide", "游离二氧化硫"),
    ("total sulfur dioxide", "总二氧化硫"),
    ("density", "密度"),
    ("pH", "pH 值"),
    ("sulphates", "硫酸盐"),
    ("alcohol", "酒精度"),
]
KEYS = [key for key, _ in FEATURES]
NAMES = dict(FEATURES)
LABELS = {0: "普通", 1: "优质"}
GOOD_FROM = 6


def load_rows(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent.parent / "data" / "winequality-red.csv"
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for index, record in enumerate(csv.DictReader(handle, delimiter=";")):
            x = {key: float(record[key]) for key in KEYS}
            quality = int(record["quality"])
            rows.append({"id": index, "x": x, "quality": quality, "label": 1 if quality >= GOOD_FROM else 0})
    return rows


def split(rows, ratio=0.3, seed=20261208):
    rng = random.Random(seed)
    train, test = [], []
    for label in sorted(LABELS):
        group = [row for row in rows if row["label"] == label]
        rng.shuffle(group)
        cut = int(round(len(group) * ratio))
        test.extend(group[:cut])
        train.extend(group[cut:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def fit_scaler(rows):
    stats = {}
    for key in KEYS:
        values = [row["x"][key] for row in rows]
        mean = sum(values) / len(values)
        var = sum((value - mean) ** 2 for value in values) / len(values)
        stats[key] = (mean, var ** 0.5 or 1.0)
    return stats


def scale(row, stats):
    return {key: (row["x"][key] - stats[key][0]) / stats[key][1] for key in KEYS}


def describe(rows):
    counts = {label: sum(1 for row in rows if row["label"] == label) for label in LABELS}
    return counts