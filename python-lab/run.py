"""Train three classic models on the wine data, run one sample, render a report."""
import argparse
import json
import unicodedata
from collections import Counter
from html import escape
from pathlib import Path

import bayes
import knn
import tree as cart
from data import FEATURES, KEYS, LABELS, NAMES, describe, fit_scaler, load_rows, scale, split


def pad(text, width):
    used = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(0, width - used)


def confusion(rows, predict_one):
    table = [[0] * len(LABELS) for _ in LABELS]
    for row in rows:
        table[row["label"]][predict_one(row)] += 1
    correct = sum(table[i][i] for i in range(len(LABELS)))
    return {"accuracy": correct / len(rows), "table": table}


def bar(value, colour="#3f7f5f"):
    width = max(0.0, min(1.0, value)) * 100
    return f'<div class="bar"><span style="width:{width:.2f}%;background:{colour}"></span></div>'


def matrix_table(table):
    head = "".join(f"<th>{LABELS[label]}</th>" for label in LABELS)
    body = ""
    for i, row in enumerate(table):
        cells = "".join(f"<td>{count}</td>" for count in row)
        body += f"<tr><th>{LABELS[i]}</th>{cells}</tr>"
    return f"<table><thead><tr><th>真实 / 预测</th>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_report(result, evaluations, importances, rules, tuning=None):
    feature_rows = "".join(
        f"<tr><th>{NAMES[key]}</th><td>{result['x'][key]:.4f}</td>"
        f"<td>{result['scaled'][key]:+.2f}</td></tr>"
        for key in KEYS
    )
    posterior = "".join(
        f"<p>{LABELS[label]} · {value:.2%}</p>{bar(value, '#3f7f5f' if label else '#8a8f9a')}"
        for label, value in sorted(result["bayes"]["posterior"].items(), key=lambda pair: -pair[1])
    )
    path = "".join(
        f"<li>{NAMES[key]} ≤ {cut:.2f} → 走{side}</li>" if go_left else
        f"<li>{NAMES[key]} &gt; {cut:.2f} → 走{side}</li>"
        for key, cut, go_left in result["tree"]["path"]
        for side in ["左支" if go_left else "右支"]
    ) or "<li>根节点直接给出分类</li>"
    neighbours = "".join(
        f"<tr><td>{index}</td><td>{dist:.3f}</td><td>{LABELS[label]}</td></tr>"
        for dist, index, label in result["knn"]["neighbours"]
    )
    ranks = "".join(
        f"<li>{NAMES[key]}：{value:.4f}</li>" for key, value in sorted(importances.items(), key=lambda pair: -pair[1])
    )
    rule_lines = "".join(
        "<li>IF " + (" AND ".join(
            f"{NAMES[key]} {'≤' if go_left else '>'} {cut:.2f}" for key, cut, go_left in rule["conditions"]
        ) or "TRUE") + f" THEN {LABELS[rule['label']]}（{rule['n']} 条，优质占比 {rule['p']:.1%}）</li>"
        for rule in rules[:12]
    )
    importance_html = (
        f"<section><h2>决策树特征重要性</h2><ul>{ranks}</ul>"
        f"<details><summary>展开 IF-THEN 规则（前 12 条）</summary><ul>{rule_lines}</ul></details></section>"
        if importances and rules else ""
    )
    evaluation_html = ""
    for name, metrics in evaluations.items():
        extra = ""
        if "size" in metrics:
            size = metrics["size"]
            extra = f" · {size['nodes']} 节点 / {size['leaves']} 叶 / 深度 {size['depth']}"
        evaluation_html += f"<h3>{escape(name)} · 准确率 {metrics['accuracy']:.2%}{extra}</h3>{matrix_table(metrics['table'])}"
    evaluation_html = f"<section><h2>留出集评估</h2>{evaluation_html}</section>" if evaluations else ""

    tuning_html = ""
    if tuning:
        k_rows = "".join(f"<tr><td>{item['k']}</td><td>{item['accuracy']:.2%}</td></tr>" for item in tuning["k_scores"])
        tree_rows = "".join(
            f"<tr><td>{item['depth']}</td><td>{item['min_leaf']}</td><td>{item['accuracy']:.2%}</td></tr>"
            for item in tuning["tree_scores"]
        )
        tuning_html = (
            "<section><h2>超参数选择</h2>"
            "<p>从训练集里再切 20% 当验证集，两个模型各自扫一遍参数。下面的准确率都来自验证集，"
            "最终报告的数字取自从未参与选择的测试集。</p>"
            f"<table><thead><tr><th>k 值</th><th>验证集准确率</th></tr></thead><tbody>{k_rows}</tbody></table>"
            f"<table><thead><tr><th>最大深度</th><th>最小叶样本</th><th>验证集准确率</th></tr></thead>"
            f"<tbody>{tree_rows}</tbody></table></section>"
        )

    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>机器学习实验报告</title>
<style>
body{{font:16px/1.7 system-ui;max-width:900px;margin:32px auto;padding:0 18px;color:#172236}}
section{{background:#f6f7fc;border:1px solid #dee4f1;border-radius:12px;padding:16px;margin:18px 0}}
.bar{{background:#e8ecf5;border-radius:6px;height:14px;overflow:hidden;margin:4px 0 12px}}
.bar span{{display:block;height:100%}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{padding:6px 10px;border:1px solid #dee4f1;text-align:left}}
pre{{overflow:auto}} summary{{cursor:pointer}}
</style>
<h1>红酒品质三模型实验</h1>
<p>数据为 UCI Wine Quality 红酒子集，标签按 quality ≥ 6 划成“优质 / 普通”。仅用于课程实验。</p>
<section><h2>样本 #{result['id']}</h2>
<p>原始 quality = {result['quality']}，真实标签 {LABELS[result['label']]}，该样本属于测试集。</p>
<table><thead><tr><th>特征</th><th>原始值</th><th>标准化后</th></tr></thead><tbody>{feature_rows}</tbody></table></section>
<section><h2>三个模型的结论</h2>
<p>决策树 · {LABELS[result['tree']['label']]}（叶内优质占比 {result['tree']['p']:.1%}，{result['tree']['n']} 条样本）</p>
<p>kNN（k = {result['k']}）· {LABELS[result['knn']['label']]}（邻居投票 {result['knn']['votes']}）</p>
<p>朴素贝叶斯 · {LABELS[result['bayes']['label']]}</p>{posterior}</section>
<section><h2>决策树判定路径</h2><ol>{path}</ol></section>
<section><h2>kNN 邻居</h2>
<table><thead><tr><th>训练样本</th><th>欧氏距离</th><th>标签</th></tr></thead><tbody>{neighbours}</tbody></table></section>
{evaluation_html}
{tuning_html}
{importance_html}
</html>"""


def tune_params(train):
    fit, valid = split(train, ratio=0.2, seed=4107)
    stats = fit_scaler(fit)
    for row in fit + valid:
        row["sx"] = scale(row, stats)
    k_scores = []
    for k in [3, 5, 9, 15, 25, 35]:
        correct = sum(1 for row in valid if knn.predict(fit, row["sx"], k)["label"] == row["label"])
        k_scores.append({"k": k, "accuracy": correct / len(valid)})
    tree_scores = []
    for depth, min_leaf in [(3, 20), (4, 20), (5, 15), (6, 10), (8, 8)]:
        root = cart.build_tree(fit, depth, min_leaf)
        correct = sum(1 for row in valid if cart.predict(root, row["x"])["label"] == row["label"])
        tree_scores.append({"depth": depth, "min_leaf": min_leaf, "accuracy": correct / len(valid)})
    best_k = max(k_scores, key=lambda item: item["accuracy"])
    best_tree = max(tree_scores, key=lambda item: (item["accuracy"], -item["depth"]))
    return {"k_scores": k_scores, "tree_scores": tree_scores, "k": best_k["k"],
            "depth": best_tree["depth"], "min_leaf": best_tree["min_leaf"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=0, help="测试集行号")
    parser.add_argument("--k", type=int, help="kNN 的邻居数，默认 5")
    parser.add_argument("--depth", type=int, help="决策树最大深度，默认 8")
    parser.add_argument("--min-leaf", type=int, help="叶节点最小样本数，默认 8")
    parser.add_argument("--tune", action="store_true", help="在训练集内部划出验证集选择超参数")
    parser.add_argument("--evaluate", action="store_true", help="在留出集上评估三个模型")
    parser.add_argument("--no-sample", action="store_true", help="只打印评估结果，不打印样本")
    parser.add_argument("--html", type=Path, help="输出 HTML 报告")
    args = parser.parse_args()

    rows = load_rows()
    train, test = split(rows)
    if not 0 <= args.case < len(test):
        parser.error(f"病例行号须为 0–{len(test) - 1}")

    tuning = None
    if args.tune:
        tuning = tune_params(train)
        args.k, args.depth, args.min_leaf = tuning["k"], tuning["depth"], tuning["min_leaf"]
    args.k = 5 if args.k is None else args.k
    args.depth = 8 if args.depth is None else args.depth
    args.min_leaf = 8 if args.min_leaf is None else args.min_leaf

    stats = fit_scaler(train)
    for row in train + test:
        row["sx"] = scale(row, stats)

    model = bayes.train(train, KEYS)
    root = cart.build_tree(train, args.depth, args.min_leaf)
    sample = test[args.case]

    def tree_pred(row):
        return cart.predict(root, row["x"])

    def knn_pred(row):
        return knn.predict(train, row["sx"], args.k)

    def bayes_pred(row):
        return bayes.predict(model, row["x"])

    case = {
        "id": sample["id"], "quality": sample["quality"], "label": sample["label"],
        "x": sample["x"], "scaled": sample["sx"], "k": args.k,
        "tree": tree_pred(sample), "knn": knn_pred(sample), "bayes": bayes_pred(sample),
    }
    evaluations, importances, rules = {}, {}, cart.rules(root)
    if args.evaluate:
        whole = cart.build_tree(train, max_depth=20, min_leaf=2)
        evaluations = {
            "决策树": dict(confusion(test, lambda row: tree_pred(row)["label"]), size=cart.size(root)),
            f"kNN（k = {args.k}）": confusion(test, lambda row: knn_pred(row)["label"]),
            "朴素贝叶斯": confusion(test, lambda row: bayes_pred(row)["label"]),
            "未剪枝决策树": dict(confusion(test, lambda row: cart.predict(whole, row["x"])["label"]), size=cart.size(whole)),
        }
        importances = cart.importance(root, len(train))
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_report(case, evaluations, importances, rules, tuning), encoding="utf-8")

    if tuning:
        print("== validation sweep ==")
        print("k  " + "  ".join(f"{item['k']}:{item['accuracy']:.2%}" for item in tuning["k_scores"]))
        print("树 " + "  ".join(f"d{item['depth']}/m{item['min_leaf']}:{item['accuracy']:.2%}" for item in tuning["tree_scores"]))
        print()
    if not args.no_sample:
        print(f"== sample #{case['id']} (quality {case['quality']}) ==")
        cells = [f"{pad(NAMES[key], 12)}{case['x'][key]:>8.3f} (z={case['scaled'][key]:+.2f})"
                 for key in KEYS]
        for i in range(0, len(cells), 2):
            print("  " + "   ".join(cells[i:i + 2]))
        print(f"gold : {LABELS[case['label']]}")
        path = "  ".join(
            f"{NAMES[key]} {'<=' if go_left else '>'} {cut:.2f}"
            for key, cut, go_left in case["tree"]["path"]
        ) or "root"
        print(f"tree : {LABELS[case['tree']['label']]}  p = {case['tree']['p']:.3f}  "
              f"leaf = {case['tree']['n']} 条")
        print(f"       {path}")
        votes = case["knn"]["votes"]
        print(f"knn  : {LABELS[case['knn']['label']]}  投票 优质 {votes.get(1, 0)} / 普通 {votes.get(0, 0)}")
        posterior = case["bayes"]["posterior"]
        print(f"bayes: {LABELS[case['bayes']['label']]}  P(优质) = {posterior[1]:.2%}  "
              f"P(普通) = {posterior[0]:.2%}")
    if evaluations:
        print()
        print(f"== hold-out evaluation ({len(test)} samples) ==")
        for name, metrics in evaluations.items():
            extra = ""
            if "size" in metrics:
                size = metrics["size"]
                extra = f"{size['nodes']} 节点 / {size['leaves']} 叶 / 深度 {size['depth']}"
            table = metrics["table"]
            print(f"{pad(name, 16)} {metrics['accuracy']:>6.2%}   [[{table[0][0]}, {table[0][1]}], "
                  f"[{table[1][0]}, {table[1][1]}]]  {extra}")
        print()
        print("== class balance ==")
        print("训练集", describe(train), "测试集", describe(test))


if __name__ == "__main__":
    main()