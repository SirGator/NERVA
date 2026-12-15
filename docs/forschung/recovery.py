"""Reproduce the homogeneous continuation experiment with a local recovery gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("naive", "learn", "frozen", "lesion", "matched")
PHASES = ("old_before", "new_before", "old_after", "new_after")


def parse(raw):
    rows = []
    for line in raw.splitlines():
        # A vector can contain a space. Preserve signed preferences and matching errors.
        row = dict(re.findall(r"(\w+)=(Some\(\[.*?\]\)|\[.*?\]|\S+)", line))
        if "seed" in row:
            base = row
        elif "phase" in row:
            rows.append({**base, **row})
        elif "response" in row:
            if row.pop("response") != rows[-1]["phase"]:
                raise ValueError("unmatched response")
            rows[-1].update(row)
    if [r["phase"] for r in rows] != list(PHASES) or any("tail" not in r for r in rows):
        raise ValueError("incomplete trial")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--replicate-tonic", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    def run(job):
        seed, profile, arm = job
        command = [ROOT / "target/release/examples/spatial_tissue", "--tissue-continuation",
                   str(seed), profile, arm]
        raw = subprocess.check_output(command, cwd=ROOT, text=True)
        (args.output / f"{seed}-{profile}-{arm}.log").write_text(raw)
        return [dict(profile=profile, **row) for row in parse(raw)]

    # Voltage and tonic controls isolate the contribution of the gain law.
    jobs = list(product(range(421, 429), ("release-gain", "tonic", "recovered"), ("learn",)))
    jobs += list(product(range(421, 429), ("recovered",), [arm for arm in ARMS if arm != "learn"]))
    if args.replicate_tonic:
        jobs = product(range(429, 445), ("tonic",), ARMS)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool, (args.output / "results.csv").open("x") as out:
        for i, rows in enumerate(pool.map(run, jobs)):
            if not i:
                writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            out.flush()


if __name__ == "__main__":
    main()
