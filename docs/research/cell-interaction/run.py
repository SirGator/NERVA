"""Measure the three isolated CPU probes. No external data or live device is needed."""
import argparse
import gzip
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
CASES = {"results": ["cell_interaction"], "recurrent": ["cell_interaction", "--recurrent"],
         "paths": ["delayed_interaction"]}


def measure(dst, key):
    command, *args = CASES[key]
    dest = dst / f"{key}.tsv"
    with dest.open("xb") as file:
        start = time.monotonic()
        with subprocess.Popen([ROOT / "target/release/examples" / command, *args], stdout=file) as p:
            _, status, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode, p.args)
        elapsed = time.monotonic()-start
        peak = usage.ru_maxrss
    if key != "paths":
        packed = dest.with_suffix(".tsv.gz")
        with packed.open("xb") as output:
            output.write(gzip.compress(dest.read_bytes(), mtime=0))
        if gzip.decompress(packed.read_bytes()) != dest.read_bytes():
            raise ValueError("archive verification failed")
        dest.unlink()
    name = "resources.tsv" if key == "results" else key + "-resources.tsv"
    (dst / name).write_text(f"elapsed_s\tpeak_KiB\n{elapsed:.8f}\t{peak}\n")
    print(key, elapsed, peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "cell_interaction",
                    "--example", "delayed_interaction"], cwd=ROOT, check=True)
    for probe in CASES:
        measure(args.directory, probe)
