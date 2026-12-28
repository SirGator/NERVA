"""Audit symmetric and one-sided local change statistics."""
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import median

from change import FREQ, counts
from check import HERE, audit, contacts, read, summary

GRID = tuple(product((16, 32, 64), ("false", "true")))


@lru_cache(maxsize=256)
def inputs(seed, p, q):
    return counts(seed, p, q, 8192)


def verify(row):
    audit(row)
    width, paired = int(row["width"]), row["paired"]
    seed, p, q = (int(row[k]) for k in ("seed", "p4", "q4"))
    key = row["arm"]
    n = inputs(seed, p, q)["both" if key.startswith("block") else key]
    assert [int(row[k]) for k in ("seen00", "seen10", "seen01", "seen11")] == n.tolist()
    assert int(row["cycles"]) == n.sum() // width and float(row["rate"]) == .1
    return (width, paired), (p, q), seed


def search(directory):
    groups = defaultdict(list)
    for row in read("windows", directory):
        assert row["arm"] == "both"
        key, freq, _ = verify(row)
        groups[key, freq].append(row)
    scores = {}
    for key in GRID:
        parts = [groups.pop((key, f)) for f in FREQ]
        for rows in parts:
            assert [int(r["seed"]) for r in rows] == list(range(15541, 15551))
        solved = [summary(rows)[0] for rows in parts]
        med = median(float(r["margin"]) for rows in parts for r in rows)
        scores[key] = (min(solved), sum(solved), med, -key[0], key[1] == "false")
        print(key, solved, med)
    assert not groups
    best = max(scores, key=scores.get)
    print("best", best, "qualified", scores[best][0] >= 8)
    return best, scores[best][0] >= 8


def confirmation(directory, best):
    groups = defaultdict(list)
    for row in read("symmetric", directory):
        key, freq, seed = verify(row)
        groups[seed, freq].append((key, row))
    summaries = defaultdict(list)
    for seed, freq in product(range(15551, 15591), FREQ):
        group = groups.pop((seed, freq))
        assert [k for k, _ in group] == [best]*5 + [(best[0], "false")]
        assert [r["arm"] for k, r in group] == ["both", "block-e", "block-i", "all", "random", "both"]
        ref, no_e, no_i, _, random, single = (r for _, r in group)
        assert random["cycles"] == ref["cycles"] == single["cycles"]
        for sign, block in (("E", no_e), ("I", no_i)):
            assert [(b, p, i, 0 if p == sign else w) for b, p, i, w in contacts(ref)] == contacts(block)
        for key, r in group:
            summaries[freq, r["arm"] if key == best else "single"].append(r)
    assert not groups
    qualified = True
    for freq in FREQ:
        solved = {}
        for arm in ("both", "single", "all", "random", "block-e", "block-i"):
            result = summary(summaries[freq, arm])
            solved[arm] = result[0]
            print(freq, arm, result[0], round(result[1], 4), result[-1])
        qualified &= solved["both"] >= 32
        if freq in ((1, 1), (3, 3)):
            qualified &= solved["both"] - solved["random"] >= 8
    print("qualified", qualified)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    best, qualified = search(path)
    if qualified:
        confirmation(path, best)
