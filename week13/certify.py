"""Independently search for a counterexample strictly below a supplied energy.

Requires NumPy. The argument is a feasible witness, as checked by the course
checker. All range comparisons use integer micro-eV.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def certify(d, target):
    g = d["grid"]
    n = g**3
    xyz = np.indices((g, g, g)).reshape(3, n).T
    weights = np.array([g*g, g, 1])
    pair = {k: np.asarray(v, dtype=np.int64) for k, v in d["pair_energy"].items()}
    # For the published grids every energy sum is safely inside signed int64.
    if max(abs(int(x)) for v in [*d["pair_energy"].values(), d["self_energy"]]
           for x in v) * 20 >= 2**63:
        raise ValueError("Energy range exceeds supported integer arithmetic")
    self_term = sum(x*y for x, y in zip(d["counts"], d["self_energy"]))
    m = int(pair["O-O"][1:].min())
    # The representative is a real site in the same signed-permutation orbit.
    representatives = np.sort(np.minimum(xyz, g-xyz), axis=1) @ weights
    if any(not np.array_equal(v, v[representatives]) for v in pair.values()):
        raise ValueError("Cubic symmetry assumption fails for this input")
    ti_sites = np.unique(representatives[1:])
    vertex_sets = 0
    pair_tests = 0
    for t in ti_sites:
        u = target-self_term-int(pair["Sr-Ti"][t])
        f = pair["Sr-O"] + pair["Ti-O"][((xyz-xyz[t]) % g) @ weights]
        sites = np.flatnonzero((np.arange(n) != t) & (np.arange(n) != 0))
        sites = sites[np.argsort(f[sites], kind="stable")]
        sorted_f = f[sites]
        for i, a in enumerate(sites[:-2]):
            # Label the oxygen with smallest field a. Later fields only increase.
            if sorted_f[i:i+3].sum() + 3*m >= u:
                break
            # b and c both follow a. Even the other two cheapest fields and
            # three independently minimal interactions must permit improvement.
            end = int(np.searchsorted(sorted_f, u-sorted_f[i]-sorted_f[i+1]-3*m))
            tail = sites[i+1:end]
            if len(tail) < 2:
                continue
            vertex_sets += 1
            v = f[tail] + pair["O-O"][((xyz[tail]-xyz[a]) % g) @ weights]
            threshold = u-f[a]
            # A candidate j needs a partner with v[k]>=min(v), V(j,k)>=m.
            keep = v + v.min() + m < threshold
            tail, v = tail[keep], v[keep]
            order = np.argsort(v, kind="stable")
            tail, v = tail[order], v[order]
            for j, b in enumerate(tail[:-1]):
                if v[j] + v[j+1] + m >= threshold:
                    break
                limit = int(np.searchsorted(v, threshold-v[j]-m))
                partners = tail[j+1:limit]
                values = v[j]+v[j+1:limit]+pair["O-O"][((xyz[partners]-xyz[b]) % g) @ weights]
                pair_tests += len(values)
                lower = np.flatnonzero(values < threshold)
                if len(lower):
                    k = lower[0]
                    return {"counterexample": list(map(int, [t,a,b,partners[k]])),
                            "energy_units": int(target-threshold+values[k])}
    return {"lower_bound_units": target, "ti_orbits": len(ti_sites),
            "conditional_sets": vertex_sets, "direct_pair_tests": pair_tests}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent/"course/crystal"))
    from check_crystal import check_solution
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("instance", type=Path)
    p.add_argument("solution", type=Path)
    args = p.parse_args()
    data, sol = [json.loads(path.read_bytes()) for path in (args.instance, args.solution)]
    check = check_solution(data, sol)
    if not check["valid"]:
        sys.exit(check["error"])
    start = perf_counter()
    result = certify(data, sol["energy_units"])
    result.update(grid=data["grid"], elapsed_seconds=perf_counter()-start)
    print(json.dumps(result))
    sys.exit(int("counterexample" in result))
