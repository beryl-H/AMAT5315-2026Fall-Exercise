"""Offline defense gate. Recompute witnesses and try to falsify every optimum."""
import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

from certify import certify

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"course/crystal"))
from check_crystal import occupied_sites, placement_energy, check_solution


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def gate(results):
    for g in [2, 4, 6, 8, 16, 18]:
        folder = "in_ref" if g == 2 else f"in_g{g}"
        source = ROOT/f"course/{folder}/instance.json"
        d = load(source)
        require(d == load(ROOT/f"course/crystal/srtio3-g{g}.json"), "Fixture mismatch")
        sol = load(results/f"sol-g{g}.json")
        check = check_solution(d, sol)
        require(check["passed"], str(check))
        proof = certify(d, sol["energy_units"])
        require(proof.get("lower_bound_units") == sol["energy_units"], str(proof))
        recorded = load(results/f"proof-g{g}.json")
        require(recorded["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest(),
                "Unexpected input digest")
        require(recorded["upper_bound_units"] == recorded["lower_bound_units"]
                == sol["energy_units"] and recorded["gap_units"] == 0,
                "Saved bounds differ from the independent certificate")
        n = g**3
        triples = math.comb(n-2, 3)
        rows = recorded["orbits"]
        require(len(rows) == proof["ti_orbits"] == recorded["ti_orbits"] and
                sum(r["multiplicity"] for r in rows) == n-1 and
                all(r["evaluated"]+r["pruned"] == triples for r in rows),
                "Invalid per-orbit coverage")
        for key in ["evaluated", "pruned"]:
            require(sum(r["multiplicity"]*r[key] for r in rows)
                    == recorded[f"orbit_weighted_{key}"], f"Incorrect {key} count")
        require(recorded["total_placements"] == (n-1)*triples and
                sum(r["evaluated"] for r in rows) == recorded["direct_evaluations"],
                "Incorrect global coverage")
        if g in [6, 8]:
            brute = load(results/f"brute-g{g}.json")
            require(check_solution(d, brute)["passed"], "Invalid brute-force witness")
            require(brute["energy_units"] == sol["energy_units"], "Brute force disagrees")
        print(f"PASS grid {g:2d}  U=L={sol['energy_units']} micro-eV  "
              f"{proof['ti_orbits']} Ti orbits  {proof['direct_pair_tests']} final comparisons")
    # Recompute perturbed placement faithfully, so it still passes the course
    # placement/energy checker. The separate optimality gate must reject it.
    sub = copy.deepcopy(sol)
    sub["sites"]["O"][0] += 1
    sub["energy_units"] = placement_energy(d, occupied_sites(d, sub))
    require(check_solution(d, sub)["passed"], "Control should be feasible")
    reply = certify(d, sub["energy_units"])
    require("counterexample" in reply, "Missed suboptimal feasible placement")
    ti, *ox = reply["counterexample"]
    better = {"grid": g, "sites": {"Sr":[0], "Ti":[ti], "O":ox},
              "energy_units":reply["energy_units"]}
    require(check_solution(d, better)["passed"] and
            better["energy_units"] < sub["energy_units"], "Invalid counterexample")
    print(f"PASS negative control: feasible E={sub['energy_units']} rejected; "
          f"verified counterexample E={better['energy_units']}")
    for change in ["energy", "collision"]:
        bad = copy.deepcopy(sol)
        if change == "energy":
            bad["energy_units"] += 1
        else:
            bad["sites"]["O"][0] = bad["sites"]["Ti"][0]
        require(not check_solution(d, bad)["passed"], f"Missed {change}")
        print(f"PASS negative control: {change} rejected")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results/official")
    gate(p.parse_args().results)
