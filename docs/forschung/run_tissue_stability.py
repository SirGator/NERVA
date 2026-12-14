"""Reproduce the fixed seed cohorts in docs/tissue-stability.md."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "target/release/examples/spatial_tissue"
COMMON = "--volleys 3 --adapt 0.04 --cap 1.05 --protect-coactive 4 4 --learning-evidence --growth-geometry --new-plastic-only --homeostasis 6"
VOLTAGE = "--voltage-gain 0.35 1"
SHELL = "--radial-growth 3"
BALL = f"{SHELL} --growth-min-distance 0"
EXCITATION = "--tissue-excitation-budget 4.16"
INHIBITION = "--tissue-inhibitory-step 0.08"
GATE = "--growth-max-active-bins 4"
JOINT = f"{EXCITATION} {INHIBITION} {GATE}"
HALF = "--tissue-release 0.5 1"
DEPRESSION = "--tissue-release 1 12000"
PARTIAL_DEPRESSION = "--tissue-release 0.5 12000"
LESIONS = ("short", "short-matched", "reciprocal", "reciprocal-matched", "inhibition")
CONDITIONS = ("learn", "frozen", "lesion", "matched")

TRANSFER_STAGES = {
    "diagnose": (range(280, 288), {
        "diag-ball": BALL,
        **{f"diag-{kind}": f"{BALL} --tissue-lesion {kind}" for kind in LESIONS},
    }),
    "validate": (range(288, 304), {
        "fixed": "", "shell": SHELL, "ball": BALL, "exc": f"{BALL} {EXCITATION}",
        "inh": f"{BALL} {INHIBITION}", "gate": f"{BALL} {GATE}", "joint": f"{BALL} {JOINT}",
    }),
    "release": (range(312, 328), {
        "release-reference": BALL, "release-shell": SHELL, "release-constant": f"{BALL} {HALF}",
        "release-depression": f"{BALL} {DEPRESSION}", "release-joint": f"{BALL} {DEPRESSION} {JOINT}",
    }),
    "scale": (range(328, 336), {
        f"scale-{size}-{label}": f"{BALL} {HALF} {size_option} {intervention} {voltage}"
        for size, size_option in ((4096, ""), (8192, "--double-tissue"))
        for label, intervention, voltage in (
            ("half", "", VOLTAGE),
            ("restored", "--full-release-after-training", VOLTAGE),
            ("no-gain", "", ""),
        )
    }),
    "gain": (range(344, 352), {
        "gain-all": f"{BALL} {HALF} {VOLTAGE} --gain-all-tissue",
        "gain-all-test": f"{BALL} {HALF} {VOLTAGE} --gain-all-tissue --test-gain-only",
        "gain-site": f"{BALL} {HALF} {VOLTAGE}",
        "gain-none": f"{BALL} {HALF}",
    }),
    "growth-cause": (range(360, 368), {
        f"growth-cause-{label}": f"{options} {HALF} {VOLTAGE} --gain-all-tissue"
        for label, options in (
            ("fixed", ""),
            ("intact", BALL),
            ("new-lesion", f"{BALL} --tissue-lesion new-excitation"),
            ("matched-lesion", f"{BALL} --tissue-lesion new-excitation-matched"),
        )
    }),
    "cycles": (range(368, 376), {
        "cycles-intact": BALL,
        "cycles-targeted": f"{BALL} --tissue-lesion cycle",
        "cycles-matched": f"{BALL} --tissue-lesion cycle-matched",
    }),
    "release-timing": (range(376, 384), {
        "release-timing-full": BALL,
        "release-timing-fast-throughout": f"{BALL} {HALF}",
        "release-timing-fast-test": f"{BALL} {HALF} --test-release-only",
        "release-timing-slow-throughout": f"{BALL} {PARTIAL_DEPRESSION}",
        "release-timing-slow-test": f"{BALL} {PARTIAL_DEPRESSION} --test-release-only",
    }),
}
PILOTS = {
    "pilot": (range(304, 312), ("shell", "joint")),
    "pilot-release": (range(336, 344), ("release",)),
    "pilot-gain": (range(352, 360), ("release-gain",)),
}


def jobs(stage):
    if stage in TRANSFER_STAGES:
        seeds, arms = TRANSFER_STAGES[stage]
        for seed, (arm, options) in product(seeds, arms.items()):
            voltage = "" if stage in ("scale", "gain", "growth-cause") else VOLTAGE
            yield seed, arm, ["--learn-transfer", str(seed), "autonomous", "48", "16",
                              *COMMON.split(), *voltage.split(), *options.split()]
    else:
        seeds, profiles = PILOTS[stage]
        for seed, profile, condition in product(seeds, profiles, CONDITIONS):
            yield seed, f"continuation-{profile}-{condition}", [
                "--tissue-continuation", str(seed), profile, condition,
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*TRANSFER_STAGES, *PILOTS])
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def run(job):
        seed, arm, options = job
        with (args.output / f"{seed}-{arm}.log").open("w") as log:
            subprocess.run([EXAMPLE, *options], cwd=ROOT, stdout=log, check=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for _ in pool.map(run, jobs(args.stage)):
            pass


if __name__ == "__main__":
    main()
