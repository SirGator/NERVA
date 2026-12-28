"""Measure a native local-circuit run, without charging compilation to training."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def measure(key, directory, args):
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "build", "--locked", "--release", "--features", "development",
                    "--example", "local_circuit"], cwd=ROOT, check=True)
    command = [ROOT / "target/release/examples/local_circuit", key, *args]
    with (directory / (key + ".tsv")).open("xb") as file:
        start = time.monotonic()
        with subprocess.Popen(command, stdout=file) as p:
            _, status, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode, p.args)
        elapsed = time.monotonic() - start
    (directory / (key + "-resources.tsv")).write_text(
        f"elapsed_s\tpeak_KiB\n{elapsed:.8f}\t{usage.ru_maxrss}\n")
    print(key, elapsed, usage.ru_maxrss)


def read(key, directory=HERE):
    with (directory / (key + ".tsv")).open() as file:
        return list(csv.DictReader(file, delimiter="\t"))


def first(directory):
    rows = read("covariance", directory)
    assert [int(r["seed"]) for r in rows] == list(range(15301, 15311))
    for r in rows:
        assert float(r["min_cov"]) < 0 and float(r["max_cov"]) < 1e-6
        assert [int(r[k]) for k in ("sources", "covariance", "correlation",
                                    "weighted", "random")] == [64, 0, 0, 0, 1]
    error = max(float(r["max_error"]) for r in rows)
    assert 0 <= error < 1e-6
    print("first window", len(rows) * 64, "sources, 0 accepted, max error", error)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        key, dst, *args = sys.argv[1:]
        measure(key, Path(dst), args)
    else:
        first(HERE)
