"""Reproduce all searches, local checks, and optional course-API receipts."""
import argparse
from pathlib import Path
import subprocess
import sys


def run(cmd, log=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = proc.stdout + proc.stderr
    if log:
        log.write_text(output, encoding="utf-8")
    print(output.rstrip(), flush=True)
    proc.check_returncode()


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("out", type=Path, help="New output folder")
p.add_argument("--online", action="store_true", help="Also check each solution with the course API")
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
binary = args.out/"brute"
run(["g++", "-std=c++17", "-O3", "-march=native", "brute.cpp", "-o", str(binary)])
for g in [2, 4, 6, 8, 16, 18]:
    tier = "ref" if g == 2 else "challenge"
    instance = Path("course/in_ref" if g == 2 else f"course/in_g{g}")/"instance.json"
    sol, proof = [args.out/f"{key}-g{g}.json" for key in ["sol","proof"]]
    run(["node","solve.cjs",str(instance),str(sol),str(proof)], args.out/f"run-g{g}.txt")
    run([sys.executable,"course/crystal/check_crystal.py",str(instance),str(sol)],
        args.out/f"local-g{g}.json")
    if args.online:
        grid_args = [] if tier == "ref" else ["--grid",str(g)]
        run([sys.executable,"course/check.py","c5",tier,str(sol),*grid_args],
            args.out/f"api-g{g}.txt")
    if g in [6,8]:
        run([sys.executable,"brute.py",str(instance),str(args.out/f"brute-g{g}.json"),
             "--binary",str(binary)])
run([sys.executable,"verify.py","--results",str(args.out)],args.out/"gate.txt")
