"""Gaussian naive Bayes for continuous features."""
import math


def train(rows, keys):
    model = {}
    for label in sorted({row["label"] for row in rows}):
        group = [row for row in rows if row["label"] == label]
        params = {}
        for key in keys:
            values = [row["x"][key] for row in group]
            mean = sum(values) / len(values)
            var = sum((value - mean) ** 2 for value in values) / len(values)
            params[key] = (mean, max(var, 1e-9) ** 0.5)
        model[label] = {"prior": len(group) / len(rows), "params": params, "n": len(group)}
    return model


def log_density(value, mean, sd):
    return -0.5 * math.log(2 * math.pi) - math.log(sd) - (value - mean) ** 2 / (2 * sd * sd)


def predict(model, x):
    scores = {}
    for label, entry in model.items():
        total = math.log(entry["prior"])
        for key, value in x.items():
            mean, sd = entry["params"][key]
            total += log_density(value, mean, sd)
        scores[label] = total
    top = max(scores.values())
    weights = {label: math.exp(score - top) for label, score in scores.items()}
    norm = sum(weights.values())
    return {"label": max(scores, key=scores.get), "posterior": {label: w / norm for label, w in weights.items()}}