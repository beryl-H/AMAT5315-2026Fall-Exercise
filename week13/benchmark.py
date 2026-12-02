"""Interleave fresh processes on the same WSL CPU for the two required comparisons."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter

from brute import encode

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("out_dir", type=Path)
p.add_argument("--repeats", type=int, default=5)
args = p.parse_args()
args.out_dir.mkdir(parents=True, exist_ok=False)
rows = []
for g in [6, 8]:
    instance = Path(f"course/in_g{g}/instance.json")
    data = json.loads(instance.read_bytes())
    as_text = encode(data)
    expected = json.loads(Path(f"results/official/sol-g{g}.json").read_bytes())["energy_units"]
    for run in range(1, args.repeats + 1):
        for method in (["brute", "pruned"] if run % 2 else ["pruned", "brute"]):
            stem = args.out_dir / f"g{g}-{run}-{method}"
            rss = stem.with_suffix(".rss")
            sol = stem.with_suffix(".json")
            proof = stem.with_suffix(".proof.json")
            if method == "brute":
                cmd, stdin = ["build/brute"], as_text
            else:
                cmd, stdin = ["node","solve.cjs",str(instance),str(sol),str(proof)], None
            start = perf_counter()
            ret = subprocess.run(["/usr/bin/time","-f","%M","-o",str(rss),*cmd],
                                 input=stdin, capture_output=True, text=True, check=True)
            elapsed = perf_counter() - start
            if method == "brute":
                sol.write_text(ret.stdout)
            record = json.loads(sol.read_bytes())
            if record["energy_units"] != expected:
                raise ValueError(f"Energy mismatch in {stem}")
            if method=="brute" and record["enumerated"]!=(g**3-1)*math.comb(g**3-2,3):
                raise ValueError("Baseline coverage mismatch")
            rows.append(dict(grid=g, method=method, repeat=run, process_seconds=elapsed,
                             peak_rss_kib=int(rss.read_text()), energy_units=expected))
with (args.out_dir/"measurements.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"{len(rows)} measured runs")
