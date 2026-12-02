"""Cross-check sets against explicit small-grid minima and bracket one off-centre minimum."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sys

from prove import SetProof

sys.path.insert(0,str(Path("course/crystal").resolve()))
from check_crystal import occupied_sites, placement_energy


def score(instance,t,oxy):
    solution={"grid":instance["grid"],"sites":{"Sr":[0],"Ti":[t],"O":list(oxy)}}
    return placement_energy(instance,occupied_sites(instance,solution))


def check_small():
    checked=[]
    for g,folder in [(2,"in_ref"),(4,"in_g4")]:
        raw=Path(f"course/{folder}/instance.json").read_bytes()
        method=SetProof(raw)
        d=json.loads(raw)
        for t,mult in method.ti.items():
            available=[s for s in range(g**3) if s not in (0,t)]
            minimum=min(score(d,t,tri) for tri in combinations(available,3))
            for threshold,exists in [(minimum,False),(minimum+1,True)]:
                result=method.decide(t,threshold)["counterexample"]
                assert bool(result)==exists
                if result: assert score(d,t,result["oxygen"])==result["energy_units"]==minimum
            checked.append(dict(grid=g,ti=t,multiplicity=mult,minimum=minimum,
                                triples=comb(len(available),3),strict_and_plus_one=True))
    return checked


def verify_large(cert):
    raw=Path("course/in_g18/instance.json").read_bytes()
    d=json.loads(raw)
    m=SetProof(raw)
    U=cert["threshold_units"]
    rows=cert["rows"]
    assert cert["input_sha256"]==sha256(raw).hexdigest() and len(rows)==219
    assert {r["ti"]:r["multiplicity"] for r in rows}==m.ti
    assert sum(m.ti.values())==5831 and cert["covered_legal_placements"]==5831*comb(5830,3)
    for row in rows:
        assert row["counterexample"] is None
        assert row["intersections"]==row["empty_intersections"]+row["refinements"]
        assert row["empty_intersections"]==row["second_oxygen_branches"]+row["refinements"]
        assert (row["status"]=="root")==(row["root_lower_units"]>=U)
    assert Counter(r["status"] for r in rows)==cert["counts"]
    assert score(d,3087,cert["feasible_witness"]["sites"]["O"])==U
    # Directly recompute all displayed lists from raw table values and literal
    # comparisons. This check never calls the bit-mask or q-block implementation.
    row=next(r for r in rows if r["ti"]==2763); x=row["example"];t=row["ti"]
    a,b=x["a"],x["b"]
    def coord(s): return divmod(s,324)[0],s//18%18,s%18
    def pair(i,j,key):
        dx,dy,dz=((v-u)%18 for u,v in zip(coord(i),coord(j)))
        return d["pair_energy"][key][(dx*18+dy)*18+dz]
    def f(s): return pair(0,s,"Sr-O")+pair(t,s,"Ti-O")
    def q(s): return f(s)+pair(a,s,"O-O")
    base=sum(v*k for v,k in zip(d["self_energy"],d["counts"]))+pair(0,t,"Sr-Ti")
    D=set(x["domain"])
    assert len(D)==len(x["domain"]) and not (D&{0,t,a,b}) and set(x["parent_block"])==D
    assert {c for c in D if pair(b,c,"O-O")<x["parent_limit"]}==set(x["parent_common"])
    assert set(x["halves"][0]["ids"]).isdisjoint(x["halves"][1]["ids"])
    assert set.union(*(set(h["ids"]) for h in x["halves"]))==D
    for h in x["halves"]:
        A=set(h["ids"]);lb=min(q(c) for c in A);limit=U-base-f(a)-q(b)-lb
        assert lb==h["q_min"] and limit==h["limit"]
        B={c for c in D if pair(b,c,"O-O")<limit}
        assert B==set(h["second_list"]) and A&B==set(h["common"])==set()
    best_here=min(score(d,t,[a,b,c]) for c in D)
    assert best_here>=U
    # At this Ti the global candidate can give a bound even when it is not
    # attainable. Find the actual class minimum by exact monotone decisions.
    lo,hi=U,score(d,t,cert["feasible_witness"]["sites"]["O"])
    path=[]
    while lo<hi:
        threshold=(lo+hi+1)//2
        witness=m.decide(t,threshold)["counterexample"]
        if witness:
            hi=witness["energy_units"]
            assert hi==score(d,t,witness["oxygen"])<threshold
        else: lo=threshold
        path.append({"threshold":threshold,"lower":lo,"upper":hi})
    at_min=m.decide(t,lo)["counterexample"]
    plus=m.decide(t,lo+1)["counterexample"]
    assert at_min is None and score(d,t,plus["oxygen"])==plus["energy_units"]==lo
    centre=m.decide(3087,U+1)["counterexample"]
    assert score(d,3087,centre["oxygen"])==centre["energy_units"]==U
    return dict(grid18_classes=len(rows),placement_count=cert["covered_legal_placements"],demo_ti=t,
        example_pair_domain=len(D),min_of_displayed_pair_domain=best_here,threshold_path=path,
        selected_ti_minimum=lo,strictly_below_class_min=at_min,class_min_plus_one_witness=plus,
        centre_U_plus_one_witness=centre)


if __name__=="__main__":
    cert=json.loads(Path(sys.argv[1]).read_bytes())
    records=dict(small_grids=check_small(),large=verify_large(cert))
    with Path(sys.argv[2]).open("x",encoding="utf8") as fp: json.dump(records,fp,indent=2)
    print(f"All {len(records['small_grids'])} small-grid Ti classes match brute force at E_min and E_min + 1.")
    print(f"Grid 18 checked all 219 rows and both displayed lists. Off-centre class minimum: {records['large']['selected_ti_minimum']} micro-eV.")
