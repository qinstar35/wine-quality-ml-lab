"""CART decision tree with Gini impurity, pre-pruning and rule export."""

CANDIDATES = 32


def gini(rows):
    total = len(rows)
    if not total:
        return 0.0
    good = sum(row["label"] for row in rows)
    p = good / total
    return 1.0 - p * p - (1.0 - p) * (1.0 - p)


def thresholds(values, limit=CANDIDATES):
    unique = sorted(set(values))
    if len(unique) <= limit:
        cuts = unique
    else:
        step = len(unique) / limit
        cuts = [unique[int(i * step)] for i in range(limit)]
    return [(a + b) / 2 for a, b in zip(cuts, cuts[1:])]


def best_split(rows):
    parent = gini(rows)
    best = None
    for key in rows[0]["x"]:
        values = [row["x"][key] for row in rows]
        for cut in thresholds(values):
            left = [row for row in rows if row["x"][key] <= cut]
            right = [row for row in rows if row["x"][key] > cut]
            if len(left) < 1 or len(right) < 1:
                continue
            score = (len(left) * gini(left) + len(right) * gini(right)) / len(rows)
            gain = parent - score
            if best is None or gain > best["gain"] + 1e-12:
                best = {"feature": key, "cut": cut, "gain": gain, "left": left, "right": right}
    return best


def leaf(rows):
    good = sum(row["label"] for row in rows)
    total = len(rows)
    return {"leaf": True, "label": 1 if good * 2 >= total else 0,
            "p": (good / total) if total else 0.0, "n": total, "good": good}


def build_tree(rows, max_depth=4, min_leaf=20, depth=0):
    if depth >= max_depth or len(rows) < 2 * min_leaf or gini(rows) == 0.0:
        return leaf(rows)
    split = best_split(rows)
    if split is None or len(split["left"]) < min_leaf or len(split["right"]) < min_leaf:
        return leaf(rows)
    return {
        "leaf": False, "feature": split["feature"], "cut": split["cut"], "gain": split["gain"],
        "n": len(rows), "p": sum(row["label"] for row in rows) / len(rows),
        "left": build_tree(split["left"], max_depth, min_leaf, depth + 1),
        "right": build_tree(split["right"], max_depth, min_leaf, depth + 1),
    }


def predict(node, x, path=None):
    path = [] if path is None else path
    while not node["leaf"]:
        go_left = x[node["feature"]] <= node["cut"]
        path.append((node["feature"], node["cut"], go_left))
        node = node["left"] if go_left else node["right"]
    return {"label": node["label"], "p": node["p"], "n": node["n"], "path": path}


def size(node):
    if node["leaf"]:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    left, right = size(node["left"]), size(node["right"])
    return {"nodes": 1 + left["nodes"] + right["nodes"], "leaves": left["leaves"] + right["leaves"],
            "depth": 1 + max(left["depth"], right["depth"])}


def importance(node, total, acc=None):
    acc = {} if acc is None else acc
    if node["leaf"]:
        return acc
    weight = node["n"] / total
    acc[node["feature"]] = acc.get(node["feature"], 0.0) + weight * node["gain"]
    importance(node["left"], total, acc)
    importance(node["right"], total, acc)
    return acc


def rules(node, conditions=None, out=None, depth=0):
    conditions = conditions or []
    out = [] if out is None else out
    if node["leaf"]:
        out.append({"conditions": list(conditions), "label": node["label"], "p": node["p"], "n": node["n"], "depth": depth})
        return out
    rules(node["left"], conditions + [(node["feature"], node["cut"], True)], out, depth + 1)
    rules(node["right"], conditions + [(node["feature"], node["cut"], False)], out, depth + 1)
    return out