#!/usr/bin/env python3
"""Check a SrTiO3 placement against the integer QUBO on its grid."""

import argparse
import json
from itertools import combinations
from pathlib import Path


def occupied_sites(instance, solution):
    """Return (species, site) pairs in species order after checking feasibility."""
    g = instance["grid"]
    if not isinstance(solution, dict):
        raise ValueError("The solution must be a JSON object.")
    if type(solution.get("grid")) is not int or solution["grid"] != g:
        raise ValueError(f"The solution must identify grid {g}.")
    sites = solution.get("sites")
    if not isinstance(sites, dict) or set(sites) != set(instance["species"]):
        raise ValueError("The sites object must contain Sr, Ti and O.")
    atoms = []
    occupied = set()
    for species, count in zip(instance["species"], instance["counts"]):
        group = sites[species]
        if not isinstance(group, list) or len(group) != count:
            raise ValueError(f"Expected {count} site(s) for {species}.")
        for site in group:
            if type(site) is not int or not 0 <= site < g**3:
                raise ValueError(f"Each site must be an integer from 0 to {g**3 - 1}.")
            if site in occupied:
                raise ValueError(f"Site {site} is occupied more than once.")
            occupied.add(site)
            atoms.append((species, site))
    return atoms


def placement_energy(instance, atoms):
    """The constraint penalties vanish on a feasible placement."""
    g = instance["grid"]
    self_energies = dict(zip(instance["species"], instance["self_energy"]))
    energy = sum(self_energies[species] for species, _ in atoms)
    for (s, i), (t, j) in combinations(atoms, 2):
        dx = (j // (g*g) - i // (g*g)) % g
        dy = (j // g % g - i // g % g) % g
        dz = (j % g - i % g) % g
        displacement = (dx*g + dy)*g + dz
        energy += instance["pair_energy"][f"{s}-{t}"][displacement]
    return energy


def reference_minimum(instance):
    """Enumerate all 8*7*C(6,3) placements, independently scoring the ten pairs.

    At g=2 each site is a three-bit coordinate. XOR therefore gives the
    periodic displacement directly, independently of placement_energy.
    """
    if instance["grid"] != 2:
        raise ValueError("Reference enumeration requires a 2 × 2 × 2 grid.")
    table = instance["pair_energy"]
    offset = sum(a*b for a, b in zip(instance["counts"], instance["self_energy"]))
    best = None
    for sr in range(8):
        for ti in range(8):
            if sr == ti:
                continue
            empty = [i for i in range(8) if i != sr and i != ti]
            for oxygen in combinations(empty, 3):
                energy = offset + table["Sr-Ti"][sr ^ ti]
                for o in oxygen:
                    energy += table["Sr-O"][sr ^ o] + table["Ti-O"][ti ^ o]
                for a, b in combinations(oxygen, 2):
                    energy += table["O-O"][a ^ b]
                if best is None or energy < best:
                    best = energy
    return best


def check_solution(instance, solution):
    try:
        atoms = occupied_sites(instance, solution)
        if type(solution.get("energy_units")) is not int:
            raise ValueError("energy_units must be a JSON integer.")
        energy = placement_energy(instance, atoms)
        if energy != solution["energy_units"]:
            raise ValueError(f"The placement has energy_units={energy}.")
    except ValueError as exc:
        return {"valid": False, "passed": False, "certified_optimal": False, "error": str(exc)}

    result = {"valid": True, "passed": True, "grid": instance["grid"],
              "energy_units": energy, "certified_optimal": False,
              "summary": "Feasible candidate with verified energy."}
    if instance["grid"] == 2:
        optimum = reference_minimum(instance)
        matches = energy == optimum
        result.update(optimum_units=optimum, certified_optimal=matches, passed=matches)
        result["summary"] = ("Reference optimum verified by exhaustive enumeration." if matches
                             else f"Feasible candidate exceeds the reference minimum by {energy - optimum} units.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path, help="e.g. srtio3-g2.json")
    parser.add_argument("solution", type=Path, help="placement with grid, sites and energy_units")
    args = parser.parse_args()
    try:
        instance = json.loads(args.instance.read_text())
        solution = json.loads(args.solution.read_text())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    result = check_solution(instance, solution)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
