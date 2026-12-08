"""k nearest neighbours on standardised features."""
from collections import Counter


def distance(a, b):
    return sum((a[key] - b[key]) ** 2 for key in a) ** 0.5


def predict(train, x, k=5):
    scored = sorted(((distance(x, row["sx"]), row) for row in train), key=lambda pair: (pair[0], pair[1]["id"]))
    neighbours = scored[:k]
    votes = Counter(row["label"] for _, row in neighbours)
    best = max(votes.items(), key=lambda pair: (pair[1], -pair[0]))
    return {
        "label": best[0],
        "p": best[1] / len(neighbours),
        "neighbours": [(round(dist, 3), row["id"], row["label"]) for dist, row in neighbours],
        "votes": dict(votes),
    }