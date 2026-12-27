"""Scores the order of the numbers apart from which numbers they are.

Run from the root of Ikaleio/dubias:  uv run --no-project --with numpy --with httpx --with zstandard python order-score/order_score.py
"""

import collections
import json
import random
import sys

import numpy as np

sys.path.insert(0, "sdk/python/src")
from lmfpd import load
from lmfpd._features import parse_numbers, positional_features
from lmfpd._sequence import padded

random.seed(1)
np.random.seed(1)


def jumps(replies):
    """A histogram of the signed jump from each number to the next, 10 wide."""
    counts = np.array([np.bincount([(b - a + 355) // 10 for a, b in zip(r, r[1:])], minlength=71)[:71] for r in replies]) + 0.5
    return np.sqrt(counts / counts.sum(1, keepdims=True))


def features(replies):
    return [positional_features(*padded(replies))[3], jumps(replies)]  # Dubias's own order features, and the jumps


def z(a):
    return (a - a.mean(-1, keepdims=True)) / a.std(-1, keepdims=True)


class OrderScore:
    """The linear discriminant from the ranking docs, on the order features only."""

    def __init__(self, blocks, labels, models, shrink=0.5):
        self.stats = [(b.mean(0), np.maximum(b.std(0), 1e-9)) for b in blocks]
        a = self.join(blocks)
        means = np.array([a[labels == k].mean(0) if (labels == k).any() else np.zeros(a.shape[1]) for k in range(models)])
        rest = a - means[labels]
        cov, d = rest.T @ rest / len(a), a.shape[1]
        cov = (1 - shrink) * cov + shrink * np.trace(cov) / d * np.eye(d)
        self.weights = np.linalg.solve(cov, means.T).T
        self.bias = -0.5 * ((self.weights * means).sum(1) - d / np.maximum(np.bincount(labels, minlength=models), 1))

    def join(self, blocks):
        scaled = [(b - mean) / sd for b, (mean, sd) in zip(blocks, self.stats)]
        return np.hstack([s / np.linalg.norm(s, axis=1, keepdims=True) * 0.5**0.5 for s in scaled])

    def __call__(self, blocks):
        return z(self.join(blocks) @ self.weights.T + self.bias)


def usual(sets, sd, mean):
    """What a model's own replies get, pulled toward the average model when there are few."""
    n = len(sets)
    spread = (sum((x - np.mean(sets)) ** 2 for x in sets) + 4 * sd**2) / (n + 4) if n else sd**2
    return (sum(sets) + 2 * mean) / (n + 2), (spread * (1 + 1 / (n + 2))) ** 0.5


def mix(a, b):
    """The numbers of reply a, in the order of reply b: its biggest number goes where b's biggest is, and so on."""
    n = min(len(a), len(b))
    numbers = sorted(a[:n])
    return [numbers[i] for i in np.argsort(np.argsort(np.array(b[:n]) + np.random.rand(n) * 0.1))]


# The library, and which of the 12 prompt conditions each reply belongs to.
replies, names, conditions = [], [], []
for line in open("data/unified_reference.jsonl"):
    row = json.loads(line)
    for s in row["samples"]:
        numbers = parse_numbers(s.get("text") or "")[: s.get("expected_count") or None]
        if len(numbers) >= 80:
            replies.append(numbers)
            names.append(row["model"]["id"])
            conditions.append((int(s["challenge_id"].split("-")[1]) - 1) // 3)
models = sorted(set(names))
labels, conditions = np.array([models.index(n) for n in names]), np.array(conditions)
blocks = features(replies)

# What each model's own replies get when their condition took no part in training.
own = collections.defaultdict(list)
for c in range(12):
    train, test = conditions != c, np.where(conditions == c)[0]
    scores = OrderScore([b[train] for b in blocks], labels[train], len(models))([b[test] for b in blocks])
    for k in set(labels[test]):
        mine = scores[labels[test] == k, k]
        if len(mine) >= 3:
            own[k].append(mine[:3].mean())
sd = np.sqrt(np.mean([np.var(v, ddof=1) for v in own.values() if len(v) > 3]))
mean = np.mean([np.mean(v) for v in own.values()])
normal = [usual(own.get(k, []), sd, mean) for k in range(len(models))]
cutoff = np.quantile([(x - normal[k][0]) / normal[k][1] for k, v in own.items() for x in v], 0.01)
score = OrderScore(blocks, labels, len(models))
detector = load()


def check(sets, title):
    sure = flagged = 0
    for model, three in sets:
        result = detector.analyze([{"text": ", ".join(map(str, r)), "expected_count": len(r)} for r in three])
        if result["prediction"] != model or (result["probability"] or 0) < 0.75:
            continue
        k = models.index(model)
        fit = (score(features(three)).mean(0)[k] - normal[k][0]) / normal[k][1]
        sure += 1
        flagged += fit < cutoff
    print(f"{title}: {len(sets)} sets, Dubias at 75% or more on {sure}, order doesn't fit on {flagged}")


ids = {m.replace(".", "-").lower(): m for m in models}
groups = collections.defaultdict(list)
for line in open("holdout/samples.jsonl"):
    row = json.loads(line)
    if row["status"] == "accepted" and row["model"].replace(".", "-").lower() in ids:
        numbers = parse_numbers(row["text"])[: row["expected_count"]]
        if len(numbers) >= 80:
            groups[ids[row["model"].replace(".", "-").lower()], row["group_id"]].append(numbers)
groups = {key: three for key, three in groups.items() if len(three) == 3}

check([(model, three) for (model, _), three in groups.items()], "Real")
mixed = []
for a in groups:
    for b in random.sample([k for k in groups if k[0] != a[0]], 4):
        mixed.append((a[0], [mix(x, y) for x, y in zip(groups[a], groups[b])]))
check(mixed, "One model's numbers in another model's order")
