"""Verify the same-window sufficient statistics trial against buffered learning."""
import argparse
import csv
from itertools import product
from pathlib import Path
import numpy as np
from run import measure
from recruitment import SEEDS as PREVIOUS, PRIMARY, history
from scarcity import FREQ, HERE, TOTALS, check_case, population, read

ONLINE = "online-2"
SEEDS = range(16071, 16111)
LESIONS = ("block-e", "block-i")


def storage(directory):
    with read("statistics", directory / "storage") as file:
        sizes = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(file, delimiter="\t")]
    assert [r["samples"] for r in sizes] == [32, 128, 512]
    for key in ("sample_bytes", "common_bytes", "evidence_bytes", "online_bytes"):
        assert len({r[key] for r in sizes}) == 1 and sizes[0][key] > 0
    for r in sizes:
        assert r["current_bytes"] == r["common_bytes"] + r["samples"] * r["sample_bytes"]
        assert r["online_bytes"] == r["common_bytes"] + 64 * 4 * 8
    for x in [0, sizes[0]["evidence_bytes"]]:
        print("bytes with shared buffer", x, [(r["samples"], r["current_bytes"]+x, r["online_bytes"]+x)
                                               for r in sizes])
    return 2*sizes[0]["online_bytes"] <= sizes[0]["current_bytes"]


def check(directory, replay):
    seeds, group = (PREVIOUS, "replay") if replay else (SEEDS, "new")
    arms = [ONLINE, PRIMARY] if replay else [ONLINE, *LESIONS, PRIMARY]
    archive = []
    if replay:
        with read("recruitment", HERE / "recruitment") as stored:
            archive = iter([r for r in csv.DictReader(stored, delimiter="\t") if r["arm"] == PRIMARY])
    with read("statistics", directory / group) as file:
        rows = csv.DictReader(file, delimiter="\t")
        solved = {a: np.zeros((len(seeds), len(FREQ)), dtype=int) for a in arms}
        changes = differing_cases = unequal = common = 0
        largest = 0.
        for (i, seed), (j, f) in product(enumerate(seeds), enumerate(FREQ)):
            graph = population(seed)
            d, w, selection, extra = history(seed, f)
            first = None
            for arm in arms:
                reader = archive if replay and arm == PRIMARY else rows
                group_rows = [next(reader) for _ in range(3)]
                case, contacts = check_case(iter(group_rows), graph, seed, f, arm,
                                            d, w, selection, first, 16, extra)
                solved[arm][i,j] = int(all(row == TOTALS for row in case))
                if arm == ONLINE:
                    first, counts, first_rows = contacts, case, group_rows
                if arm == PRIMARY:
                    for current, other in zip(first_rows, group_rows, strict=True):
                        assert all(current[key] == other[key] for key in (
                            "d1", "d2", "w1", "w2", "accepted", "extra", "missed", "gaps", "singles", "cycles"))
                    a, b = [{x[:3]: np.float32(x[3]) for x in plan} for plan in (first, contacts)]
                    changes += int(a.keys() != b.keys())
                    for key in a.keys() & b.keys():
                        common += 1
                        unequal += int(a[key] != b[key])
                        largest = max(largest, abs(float(a[key])-float(b[key])))
                    differing_cases += int(case != counts)
        assert next(rows, None) is None
        if replay:
            assert next(archive, None) is None
    diff = solved[ONLINE] - solved[PRIMARY]
    print(group, "different plans", changes, "unequal weights", unequal, "of", common,
          "largest", largest, "different grids", differing_cases, "changed completion", int(abs(diff).sum()))
    for arm, scores in solved.items():
        print(group, arm, scores.sum(axis=0), int(scores.sum()), "all seven", int(scores.all(axis=1).sum()))
    return (100*changes <= diff.size and abs(diff.sum()) <= 3 and abs(diff.sum(axis=0)).max() <= 3)


def report(directory):
    sufficient = storage(directory)
    check(directory, True)
    equivalent = check(directory, False)
    print("primary", sufficient and equivalent)
    for name in ("storage", "new", "replay"):
        with read("statistics-resources", directory / name) as f:
            [r] = csv.DictReader(f, delimiter="\t")
        assert 0 < float(r["elapsed_s"]) < np.inf and int(r["peak_KiB"]) > 0
        print(name, r["elapsed_s"], "s", r["peak_KiB"], "KiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", type=Path)
    group.add_argument("--report", type=Path, default=HERE / "statistics")
    args = parser.parse_args()
    if args.run:
        for name in ("storage", "new", "replay"):
            measure("statistics", args.run / name, [] if name == "new" else [name])
    report(args.run or args.report)
