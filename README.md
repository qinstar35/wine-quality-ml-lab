# 红酒品质三模型实验

AI 导论课程机器学习部分的作业。用三种经典算法对 UCI 红酒数据集做二分类，比较它们在同一份数据上的表现。

## 实验设定

- 数据：UCI Wine Quality 的红酒子集 `data/winequality-red.csv`，1599 条，11 个理化指标（固定酸度、挥发性酸度、柠檬酸、残糖、氯化物、游离二氧化硫、总二氧化硫、密度、pH、硫酸盐、酒精度），另有一列 quality（3~8 分）。
- 标签：`quality >= 6` 记为「优质」，否则「普通」。
- 划分：按标签分层抽样，7:3 分成训练集 1120 条、测试集 479 条，随机种子 20261208。
- 算法：CART 决策树、k 近邻、高斯朴素贝叶斯，全部自己实现，只用 Python 标准库。
- 调参：从训练集里再切 20% 做验证集，用来选 k 和树的深度/最小叶样本；测试集只用来出最终数字。

## 结果

| 模型 | 测试集准确率 | 说明 |
| --- | --- | --- |
| 决策树（深度 6，最小叶样本 10） | 72.23% | 37 节点 / 19 叶 |
| k 近邻（k = 5） | 72.65% | 欧氏距离，特征已标准化 |
| 高斯朴素贝叶斯 | 74.11% | 各特征独立假设 |
| 决策树（不限深度） | 77.66% | 209 节点 / 105 叶，过拟合 |

## 运行

需要 Python 3.10 以上，不用装任何第三方库。

```bash
# 完整流程：调参 + 评估 + 生成报告页
python python-lab/run.py --case 357 --tune --evaluate --html reports/evaluation.html

# 单独看某个样本，三个模型各自的判断
python python-lab/run.py --case 357 --k 5 --depth 6 --min-leaf 10 --html reports/case.html
python python-lab/run.py --case 39  --k 5 --depth 6 --min-leaf 10 --html reports/case2.html
```

`--case` 是测试集里的行号，`--html` 会把结论渲染成一个网页，方便截图。加 `--no-sample` 只打印评估结果，报告里的图 1、图 2 就是这么截的。不加参数时用的就是上面选出来的那组值（k=5，深度 8，最小叶样本 8），所以直接跑 `python python-lab/run.py --evaluate` 也能复现表里的数字。

## 文件

```
ml-lab/
├── data/winequality-red.csv   原始数据
├── python-lab/
│   ├── data.py   读 CSV、分层划分、标准化
│   ├── tree.py   CART 决策树（Gini、预剪枝、规则导出）
│   ├── knn.py    k 近邻
│   ├── bayes.py  高斯朴素贝叶斯
│   └── run.py    命令行入口、调参、评估、HTML 报告
└── reports/      运行后生成的网页与截图
```

数据来源：P. Cortez 等，*Modeling wine preferences by data mining from physicochemical properties*，2009。数据集仅用于课程实验。