#!/usr/bin/env python3
"""Re-run the five-state reference and compare it with the saved GPU output."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("reference_binary", help="Path to simple-ngram-bb")
args = parser.parse_args()

rows = json.loads((HERE / "reference-results.json").read_text())
gpu_input = (HERE / "gpu-input.txt").read_text().splitlines()
expected_input = [seed + "_------_------" for seed, _ in rows]
if gpu_input != expected_input:
    raise SystemExit("GPU input differs from the padded reference cases")

rerun = []
halt_checks = []
for seed, previous in rows:
    result = subprocess.run(
        [args.reference_binary, "--machine=" + seed, "--radius", "2"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    if "loops forever" in result.stdout:
        classified = True
    elif "may halt" in result.stdout:
        classified = False
    else:
        raise SystemExit("Unexpected reference output for " + seed)
    if classified != previous:
        raise SystemExit("Reference result changed for " + seed)
    if not classified:
        transitions = [seed.replace("_", "")[i:i + 3] for i in range(0, 30, 3)]
        tape, head, state = {}, 0, 0
        for step in range(1, 100_001):
            action = transitions[2 * state + tape.get(head, 0)]
            if action == "---":
                halt_checks.append(step)
                break
            tape[head] = int(action[0])
            head += 1 if action[1] == "R" else -1
            state = ord(action[2]) - ord("A")
        else:
            raise SystemExit("Undecided reference case did not halt within 100000 checks: " + seed)
    rerun.append((seed, classified))

reference = Counter(seed + "_------_------" for seed, value in rerun if value)
gpu = Counter(line.split("\t", 1)[0] for line in
              (HERE / "gpu-nonhalt.txt").read_text().splitlines())
gpu_only = sum((gpu - reference).values())
reference_only = sum((reference - gpu).values())
print(f"Cases: {len(rows)}; reference nonhalt: {sum(reference.values())}; "
      f"GPU nonhalt: {sum(gpu.values())}")
print(f"GPU-only: {gpu_only}; reference-only: {reference_only}")
print(f"Reference-unknown cases reaching halt: {len(halt_checks)}; "
      f"maximum transition checks: {max(halt_checks, default=0)}")
if gpu_only or reference_only:
    raise SystemExit(1)
