"""Recompute the activity of every tested circuit on the full amplitude grid."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import median
import sys
import numpy as np
from check import HERE, NOMINAL, population, contacts, counts, read, splitmix
from change import FREQ
from windows import inputs

LEVELS = np.array([0] + list(range(70, 131, 2)), dtype=np.float32) / 100
A, B = (x.ravel() for x in np.meshgrid(LEVELS, LEVELS, indexing="ij"))
GROUP = (A > 0) * 1 + (B > 0) * 2
TARGET = np.where((GROUP == 1) | (GROUP == 2), 1, -1)
TOTALS = (1, 31, 31, 961)
ARMS = ("static", "half", "raw", "soft", "block-e", "block-i", "restored", "lowered", "random")


@lru_cache(maxsize=12)
def currents(seed, profile):
    signs, a, b, t = population(seed)
    d = np.float32(1 if profile in ("static", "lowered") else 4)

    def transfer(u):
        if profile == "static":
            return u
        if profile == "half":
            return .5*u
        return u/(1+np.exp(.5*u-2))

    norm = transfer(d)
    x = np.maximum(0, (a/norm)[:, None]*transfer(d*A) + (b/norm)[:, None]*transfer(d*B) - t[:, None])
    assert x.max() < (2.8 if profile == "soft" else 4.)
    return signs, transfer(x)


def audit(r):
    seed, p, q = (int(r[k]) for k in ("seed", "p4", "q4"))
    exp = inputs(seed, p, q)["both"]
    assert [int(r[k]) for k in ("seen00", "seen10", "seen01", "seen11")] == exp.tolist()
    assert int(r["cycles"]) == exp.sum()//16 and float(r["rate"]) == .1
    arm = r["arm"]
    signs, x = currents(seed, arm if arm in ("static", "half", "lowered") else "soft")
    check_graph(r, signs, x)
    return seed, (p, q)


def check_graph(r, signs, x, *, gates=None):
    c = contacts(r)
    assert len({i for _, _, i, _ in c}) == len(c) <= 16
    births = [b for b, *_ in c]
    assert sorted(set(births)) == births and all(0 < b <= int(r["cycles"]) for b in births)
    y = np.zeros_like(A)
    for _, sign, i, w in sorted(c, key=lambda a: a[2]):
        assert 0 <= i < 64 and signs[i] == sign and 0 <= w <= 4
        # runtime/iterative/execution.rs applies the source gate to the
        # coefficient before multiplying by activity. FP32 is not associative.
        coefficient = np.float32(w if sign == "E" else -w)
        gated = coefficient if gates is None else coefficient*gates[i]
        y += gated*x[i]
    for sign in ("E", "I"):
        assert int(r[sign.lower()]) == sum(w > 0 and s == sign for _, s, _, w in c)
    y = np.maximum(0, y)
    margin = TARGET*(y-.5)
    assert abs(margin.min() - float(r["margin"])) < 2e-5
    actual = tuple(int(np.sum((GROUP == k) & (margin > 0))) for k in range(4))
    assert actual == counts(r), (r["seed"], r.get("p4",r.get("p16")), r.get("q4",r.get("q16")),
                                 r.get("background"), r["arm"], actual, counts(r))
    for (a, b), k in zip(NOMINAL, ("y0", "ya", "yb", "yab")):
        v, = y[(A == a) & (B == b)]
        assert abs(float(v) - float(r[k])) < 2e-5


def matched(seed, base):
    rng = splitmix(seed ^ 0x98a0_b347)
    order = list(range(64))
    for i in reversed(range(1, 64)):
        j = next(rng) % (i+1)
        order[i], order[j] = order[j], order[i]
    signs = population(seed)[0]
    for born, sign, _, _ in base:
        index = next(x for x in order if signs[x] == sign)
        order.remove(index)
        yield born, sign, index


def check(directory):
    groups, by = defaultdict(list), defaultdict(list)
    for row in read("amplitude", directory):
        key = audit(row)
        groups[key].append(row)
        by[key[1], row["arm"]].append(row)
    for s, freq in product(range(15591, 15631), FREQ):
        group = groups.pop((s, freq))
        assert tuple(r["arm"] for r in group) == ARMS
        _, _, _, ref, no_e, no_i, restore, lower, random = group
        assert ref == dict(restore, arm="soft")
        base = contacts(ref)
        assert base == contacts(lower)
        assert all(abs(float(ref[k]) - float(lower[k])) < 2e-5 for k in ("ya", "yb", "yab"))
        for sign, block in (("E", no_e), ("I", no_i)):
            assert [(b, p, i, 0 if p == sign else w) for b, p, i, w in base] == contacts(block)
        assert [c[:3] for c in contacts(random)] == list(matched(s, base))
    assert not groups
    qualified = choice = release = True
    for freq in FREQ:
        solved = {}
        for arm in ARMS:
            records = by[freq, arm]
            n = sum(counts(r) == TOTALS for r in records)
            solved[arm] = n
            margins = [float(r["margin"]) for r in records]
            cases = np.sum([counts(r) for r in records], axis=0)/np.array(TOTALS)/len(records)
            active = [sum(int(r[k]) for r in records)/len(records) for k in ("e","i")]
            print(freq, arm, n, "median", round(median(margins),5), "worst", round(min(margins),5),
                  "macro", round(cases.mean(),6), "cases", cases.round(6), "E I", *active)
        n = solved["soft"]
        qualified &= (n >= 32 and n-max(solved[k] for k in ("static","half","lowered")) >= 8
                      and max(solved["block-e"],solved["block-i"]) == 0)
        choice &= n-solved["random"] >= 8
        release &= n-solved["raw"] >= 8
    print("amplitude", qualified, "choice", choice, "release", release)


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
