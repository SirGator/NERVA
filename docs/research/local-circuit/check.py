"""Reconstruct every tested circuit and check the matched counterfactuals."""
import statistics as st
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
import numpy as np
from run import HERE, first, read


def splitmix(seed):
    mask = (1 << 64) - 1
    while True:
        seed = (seed + 0x9e3779b97f4a7c15) & mask
        x = seed
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9 & mask
        x = (x ^ (x >> 27)) * 0x94d049bb133111eb & mask
        yield x ^ (x >> 31)


LEVELS = np.array([0] + list(range(90, 111)), dtype=np.float32) / 100
A, B = (x.ravel() for x in np.meshgrid(LEVELS, LEVELS, indexing="ij"))
GROUP = (A > 0) * 1 + (B > 0) * 2
TARGET = np.where((GROUP == 1) | (GROUP == 2), 1, -1)
NOMINAL = [(0, 0), (1, 0), (0, 1), (1, 1)]
TOTALS = (1, 21, 21, 441)
ARMS = ("paired", "block-e", "block-i", "restored", "coincidence", "independent",
        "silent", "constant", "random", "fixed")


@lru_cache(maxsize=64)
def population(seed):
    rng = splitmix(seed)
    signs = ["E"] * 32 + ["I"] * 32
    for i in reversed(range(1, 64)):
        j = next(rng) % (i + 1)
        signs[i], signs[j] = signs[j], signs[i]
    draws = np.array([next(rng) >> 40 for _ in range(192)], np.float32).reshape(64, 3) / 16777216.
    a, b = 0.6 + 0.8 * draws[:, :2].T
    t = 2 * draws[:, 2]
    return signs, a, b, t


@lru_cache(maxsize=64)
def cells(seed):
    signs, a, b, t = population(seed)
    response = np.maximum(0, a[:, None]*A + b[:, None]*B - t[:, None])
    return signs, response


def contacts(r):
    return [(int(born), p, int(i)-4, float(w))
            for born, p, i, w in (c.split(":") for c in r["contacts"].split(",") if c != "-")]


def counts(r):
    return tuple(int(r[k]) for k in ("quiet", "a", "b", "ab"))


def audit(r):
    c = contacts(r)
    assert len({i for _, _, i, _ in c}) == len(c) <= 16
    if r["arm"] == "fixed":
        assert all(b == 0 for b, *_ in c)
    else:
        births = [b for b, *_ in c]
        assert sorted(set(births)) == births and all(0 < b <= int(r["cycles"]) for b in births)
    signs, x = cells(int(r["seed"]))
    y = np.zeros_like(A)
    for _, p, i, w in sorted(c, key=lambda row: row[2]):
        assert 0 <= i < 64 and signs[i] == p and 0 <= w <= 4
        y += (w if p == "E" else -w) * x[i]
    y = np.maximum(0, y)
    for sign in ("E", "I"):
        assert int(r[sign.lower()]) == sum(w > 0 and p == sign for _, p, _, w in c)
    margin = TARGET * (y - 0.5)
    assert abs(margin.min() - float(r["margin"])) < 2e-5
    assert tuple(np.sum((GROUP == k) & (margin > 0)) for k in range(4)) == counts(r)
    for (a, b), k in zip(NOMINAL, ("y0", "ya", "yb", "yab")):
        v, = y[(A == a) & (B == b)]
        assert abs(float(v) - float(r[k])) < 2e-5
    assert (counts(r) == TOTALS) == (float(r["margin"]) > 0)


def summary(rows):
    solved = sum(counts(r) == TOTALS for r in rows)
    med = st.median(float(r["margin"]) for r in rows)
    hits = np.sum([counts(r) for r in rows], axis=0)
    macro = (hits / TOTALS / len(rows)).mean()
    return solved, med, *hits.tolist(), round(float(macro), 6)


def classify(directory):
    groups = defaultdict(list)
    for r in read("development", directory):
        audit(r)
        assert r["arm"] == "paired"
        groups[float(r["rate"]), int(r["cycles"])].append(r)
    assert set(groups) == set(product((.02, .05, .1), (32, 128, 512)))
    for k, group in groups.items():
        assert [int(r["seed"]) for r in group] == list(range(15301, 15311))
        print(k, *summary(group))
    best = max(groups, key=lambda k: (*summary(groups[k])[:2], -k[1], -k[0]))
    assert best == (.05, 32) and summary(groups[best])[0] >= 8
    groups.clear()
    arms = defaultdict(list)
    for r in read("confirmation", directory):
        audit(r)
        assert (float(r["rate"]), int(r["cycles"])) == best
        arms[r["arm"]].append(r)
        groups[int(r["seed"])].append(r)
    assert list(groups) == list(range(15311, 15351))
    for group in groups.values():
        assert tuple(r["arm"] for r in group) == ARMS
        ref, no_e, no_i, restore, hebb, _, silent, _, random, fixed = group
        assert ref == dict(restore, arm="paired")
        base = contacts(ref)
        assert not contacts(silent) and int(hebb["i"]) == 0
        for sign, block in (("E", no_e), ("I", no_i)):
            assert [(b, p, i, 0 if p == sign else w) for b, p, i, w in base] == contacts(block)
        assert [c[:2] for c in base] == [c[:2] for c in contacts(random)]
        assert [c[1:3] for c in contacts(random)] == [c[1:3] for c in contacts(fixed)]
    for k, rows in arms.items():
        print(k, *summary(rows))
    solved = {k: summary(rows)[0] for k, rows in arms.items()}
    paired = solved["paired"]
    print("pairing", paired >= 32 and max(solved["block-e"], solved["block-i"]) == 0
          and max(solved[k] for k in ("silent", "independent", "constant")) <= 4)
    print("choice", paired - max(solved["random"], solved["fixed"]) >= 8)
    for p in ("E", "I"):
        print("first", p, st.median(next(b for b, sign, *_ in contacts(r) if sign == p)
                                   for r in arms["paired"]))


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    first(path)
    classify(path)
