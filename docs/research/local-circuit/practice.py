"""Separate post-growth learning opportunities from extra observations and partners."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from itertools import product
from pathlib import Path
import numpy as np
from run import measure
from scarcity import (FREQ, HERE, TOTALS, WARM, above, adapt, check_case,
                      population, read, signals)
from eligibility import BLOCK
from lags import matches

SEEDS = range(16231, 16331)
ARMS = ("4", "8", "16", "repeat")
MEAN = "average-2"


def switched(states, index, arm):
    """Update after observing index, including any pairs after the 16th update."""
    h = 16 if arm == "repeat" else int(arm)
    matrix = matches(states, h, "all")
    for lag in range(5, h+1):
        # The four retained states are index-3 through index.
        matrix[lag-1, :index-3+lag] = False
    if arm != "repeat":
        return matrix
    counts = matrix.sum(axis=0)
    out = np.zeros_like(matrix, dtype=np.int16)
    out[matrix.argmax(axis=0), np.arange(len(counts))] = counts
    out[:, :index+1] = matrix[:, :index+1]
    return out


def history(side, bits):
    singles = side[WARM:, 0] != side[WARM:, 1]
    count = matches(side, 4, "all").sum(axis=0).cumsum()
    start = int(np.searchsorted(count, 16*16))
    assert start < len(count)
    for arm in ARMS:
        actual = switched(side, start, arm)
        true = switched(bits, start, arm)
        common = int(np.minimum(actual, true).sum())
        counts = actual.sum(axis=0)
        n = int(counts.sum())
        gaps = int(np.arange(1, len(actual)+1) @ actual.sum(axis=1))
        solo = int(actual[:, singles].sum())
        assert np.array_equal(counts[:start+1].cumsum(), count[:start+1])
        if arm == "16":
            full = counts
        if arm == "repeat":
            assert np.array_equal(counts, full)
        yield arm, (n, n-common, int(true.sum())-common), dict(gaps=gaps, singles=solo)


def label(arm):
    return "practice-" + ("repeat" if arm == "repeat" else f"all{arm}-16")


def verify(root):
    shape = len(SEEDS), len(FREQ)
    scores = {(a, v): np.zeros((*shape, 3, 4), int) for a in ARMS
              for v in [label(a), MEAN] + (BLOCK if a == "16" else [])}
    totals = {a: np.zeros((*shape, 3), int) for a in ARMS}
    mismatched = []
    with ExitStack() as stack:
        rows = {a: csv.DictReader(stack.enter_context(read("practice", root/a)), delimiter="\t") for a in ARMS}
        for (u,s), (j,f) in product(enumerate(SEEDS), enumerate(FREQ)):
            graph = population(s)
            d, bits, inputs = signals(s, *f)
            side = above(inputs, 256)
            weights, _ = adapt(inputs, enabled=side)
            partners, receptors = None, None
            for arm, selection, extra in history(side, bits):
                totals[arm][u,j] = selection
                intact = None
                for a in [label(arm), MEAN] + (BLOCK if arm == "16" else []):
                    cases = [next(rows[arm]) for _ in range(3)]
                    grid, links = check_case(iter(cases), graph, s, f, a, d, weights, selection,
                                             intact, 16, extra)
                    if a == MEAN:
                        intact = links
                    if receptors is None:
                        receptors = cases[0]["w1"], cases[0]["w2"]
                    assert all((r["w1"],r["w2"]) == receptors for r in cases)
                    plan = [c[:3] for c in links]
                    if partners is None:
                        partners = plan
                    if partners != plan or [c[0] for c in plan] != list(range(1,17)):
                        mismatched.append((s, f, arm, a))
                    scores[arm, a][u,j] = grid
        assert all(next(r, None) is None for r in rows.values())
    if mismatched:
        raise ValueError(f"{len(mismatched)} unmatched recruitment schedules, first {mismatched[0]}")
    for a in ARMS:
        with read("practice-resources", root/a) as file:
            [info] = csv.DictReader(file, delimiter="\t")
        assert 0 < float(info["elapsed_s"]) < np.inf and int(info["peak_KiB"]) > 0
        print(a, info, "mean windows", (totals[a][:,:,0]//16).mean(axis=0),
              "pairs extra missed", totals[a].sum(axis=(0,1)))
    return scores


def contrast(difference):
    common = difference[:, :4].sum()
    rare = difference[:, 4:]
    by_seed = rare.sum(axis=1)
    wins = (by_seed > 0).sum()
    print("by condition", difference.sum(axis=0), "common", common, "rare", rare.sum(),
          "wins", wins, "losses", (by_seed < 0).sum(), "gains", (rare > 0).sum(),
          "lost", (rare < 0).sum())
    return rare.sum(), wins, common, rare.sum(axis=0).min()


def report(root):
    scores = verify(root)
    solved = {}
    for (arm, name), grid in scores.items():
        values = (grid == TOTALS).all(axis=(2,3)).astype(int)
        print(arm, name, values.sum(axis=0), values.sum(), "all seven", values.all(axis=1).sum(),
              "errors", (TOTALS-grid).sum(axis=(0,1,2)))
        if name == MEAN:
            solved[arm] = values
    diff, wins, often, least = contrast(solved["16"] - solved["4"])
    print("primary", diff >= 15 and wins >= 12 and least > 0 and often >= -2,
          "absolute", solved["16"].sum(axis=0).min() >= 98)
    diff, wins, _, _ = contrast(solved["16"] - solved["repeat"])
    print("earlier distinct observations", diff >= 10 and wins >= 8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", type=Path)
    group.add_argument("--report", type=Path, default=HERE/"practice")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.run:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda a: measure("practice", args.run/a, [a]), ARMS))
    report(args.run or args.report)
