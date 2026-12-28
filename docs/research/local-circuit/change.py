"""Reconstruct irregular inputs, admission counts, matched lesions and outcomes."""
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
import numpy as np
from check import HERE, audit, contacts, read, splitmix, summary

PAIRS = 4096
FREQ = ((1, 1), (2, 2), (3, 3), (1, 3))


def counts(seed, p, q, pairs=PAIRS):
    gen = splitmix(seed ^ (p << 36) ^ (q << 48) ^ 0x842e8077)
    levels = np.fromiter((next(gen) >> 62 for i in range(4 * pairs)),
                         dtype=np.uint8).reshape((pairs, 2, 2))
    x = levels < np.array([p, q])
    change = x[:, 0] != x[:, 1]
    both = change.all(axis=1)
    random = np.arange(pairs) < both.sum()
    rng = splitmix(seed ^ (p << 32) ^ (q << 48) ^ 0x98b2aaa1)
    for i in reversed(range(1, pairs)):
        j = next(rng) % (i + 1)
        random[i], random[j] = random[j], random[i]
    cases = x[:, 1, 0] + 2*x[:, 1, 1]
    return {key: np.bincount(cases[mask], minlength=4)
            for key, mask in (("all", slice(None)), ("either", change.any(axis=1)),
                              ("both", both), ("random", random))}


def check(directory):
    groups = defaultdict(list)
    for row in read("change", directory):
        audit(row)
        groups[int(row["seed"]), int(row["p4"]), int(row["q4"])].append(row)
    summary_groups = defaultdict(list)
    totals = defaultdict(lambda: np.zeros(4, dtype=int))
    for seed, (p, q) in product(range(15501, 15541), FREQ):
        group = groups.pop((seed, p, q))
        assert [r["arm"] for r in group] == ["all", "either", "both", "block-e", "block-i", "random"]
        n = counts(seed, p, q)
        for r in group:
            arm = r["arm"]
            expected = n["both" if arm.startswith("block") else arm]
            assert [int(r[k]) for k in ("seen00", "seen10", "seen01", "seen11")] == expected.tolist()
            assert int(r["cycles"]) == expected.sum() // 16 and float(r["rate"]) == .1
            if arm.startswith("block"):
                sign = arm[-1].upper()
                assert contacts(r) == [(b, s, i, 0 if s == sign else w)
                                       for b, s, i, w in contacts(group[2])]
            totals[p, q, arm] += expected
            summary_groups[p, q, arm].append(r)
    assert not groups
    for p, q in FREQ:
        solved = {}
        for arm in ("all", "either", "both", "random", "block-e", "block-i"):
            key = p, q, arm
            result = summary(summary_groups[key])
            solved[arm] = result[0]
            print(key, result[0], round(result[1], 4), result[-1], int(totals[key].sum()), totals[key])
        if p == q != 2:
            print("qualified", solved["both"] >= 32
                  and solved["both"] - max(solved["all"], solved["random"]) >= 8)


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
