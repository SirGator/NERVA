"""Recompute source identities, comparisons and nonmonotone response scores."""
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

from check import HERE, audit, contacts, read, summary

ARMS = ("local", "block-e", "block-i", "restored", "random", "fixed", "mean", "zero", "rare", "often")


def select(directory, name, signals):
    groups = defaultdict(list)
    for r in read(name, directory):
        audit(r)
        assert int(r["signals"]) == signals and r["arm"] == "local"
        groups[int(r["gain"]), float(r["rate"]), int(r["cycles"])].append(r)
    assert set(groups) == set(product((1, 2, 4, 8), (.02, .05, .1), (32, 128, 512)))
    for group in groups.values():
        assert [int(r["seed"]) for r in group] == list(range(15401, 15411))
    best = max(groups, key=lambda k: (*summary(groups[k])[:2], -k[2], -k[1], -k[0]))
    assert summary(groups[best])[0] >= 8
    print(name, best, *summary(groups[best]))
    return best


def verify(group):
    assert tuple(r["arm"] for r in group) == ARMS
    ref, no_e, no_i, restore, random, fixed, _, zero, *_ = group
    assert ref == dict(restore, arm="local")
    assert not contacts(zero)
    for sign, block in (("E", no_e), ("I", no_i)):
        assert [(b, p, i, 0 if p == sign else w) for b, p, i, w in contacts(ref)] == contacts(block)
    assert [c[:2] for c in contacts(ref)] == [c[:2] for c in contacts(random)]
    assert [c[1:3] for c in contacts(random)] == [c[1:3] for c in contacts(fixed)]


def report(rows):
    for arm in ARMS:
        branch = [r for r in rows if r["arm"] == arm]
        print(arm, *summary(branch), "medians",
              *(round(median(float(r[k]) for r in branch), 3) for k in ("ya", "yb", "yab")))
    solved = {arm: summary([r for r in rows if r["arm"] == arm])[0] for arm in ARMS}
    print("qualified", solved["local"] >= 32 and solved["block-e"] == solved["block-i"] == 0
          and solved["local"] - solved["mean"] >= 8)


def check(directory):
    experiments = read("regulation", directory)
    assert len(experiments) == 800
    for name, signals in (("receptors", 2), ("neighbors", 8)):
        gain, rate, cycles = select(directory, name, signals)
        rows = [r for r in experiments if int(r["signals"]) == signals]
        groups = defaultdict(list)
        for r in rows:
            arm = r["arm"]
            audit(r)
            assert int(r["gain"]) == (0 if arm == "mean" else gain)
            assert float(r["rate"]) == rate and int(r["cycles"]) == cycles
            assert float(r["level"]) == (0 if arm == "zero" else .5)
            assert int(r["frequency"]) == {"rare": 1, "often": 3}.get(arm, 2)
            groups[int(r["seed"])].append(r)
        assert list(groups) == list(range(15411, 15451))
        for group in groups.values():
            verify(group)
        report(rows)


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
