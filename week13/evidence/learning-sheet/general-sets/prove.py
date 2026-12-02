"""Exact threshold decisions on SrTiO3 grids using sets of third-oxygen sites.

From the extracted project root run python evidence/learning-sheet/general-sets/prove.py
with --output new.json. Only NumPy and the course input/solution are needed.
"""
import argparse
from bisect import bisect_left
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np


def coordinates(site, g):
    return [site // (g*g), site // g % g, site % g]


def lowest_bit(mask):
    return (mask & -mask).bit_length() - 1


def unpack(mask):
    result = []
    while mask:
        result.append(lowest_bit(mask))
        mask &= mask - 1
    return result


class SetProof:
    def __init__(self, raw):
        d = json.loads(raw)
        if d["counts"] != [1, 1, 3] or d["species"] != ["Sr", "Ti", "O"]:
            raise ValueError("Requires one Sr, one Ti and three O")
        self.sha = sha256(raw).hexdigest()
        self.g = g = d["grid"]
        self.n = n = g**3
        self.ids = np.arange(n)
        self.xyz = np.indices((g,g,g)).reshape(3,n).T
        self.weights = np.array([g*g,g,1])
        self.pairs = {k: np.array(v, dtype=np.int64) for k,v in d["pair_energy"].items()}
        if max(abs(int(x)) for values in [d["self_energy"],*d["pair_energy"].values()] for x in values)*32 >= 2**63:
            raise ValueError("Integer energy exceeds this verifier's range")
        self.self_cost = sum(x*y for x,y in zip(d["self_energy"],d["counts"]))
        self.oo = self.pairs["O-O"]
        self.min_pair = int(self.oo[1:].min())
        self.levels = sorted(set(map(int,self.oo[1:])))
        # Signed permutations act on periodic lattice coordinates. Some induce
        # identical maps on g=2. Keep the group elements for orbit–stabilizer.
        self.maps = np.vstack([((self.xyz[:,p]*s)%g)@self.weights
                             for p in permutations(range(3)) for s in product([-1,1], repeat=3)])
        reps = self.maps.min(axis=0)
        if any(not np.array_equal(v,v[reps]) for v in self.pairs.values()):
            raise ValueError("The input lacks the symmetry used to combine Ti sites")
        self.ti = {int(t):int(k) for t,k in zip(*np.unique(reps[1:],return_counts=True))}
        self.oo_from = lru_cache(maxsize=160)(self._oo_from)
        self.mask_below = lru_cache(maxsize=8192)(self._mask_below)

    def _oo_from(self, site):
        return np.roll(self.oo.reshape((self.g,)*3),coordinates(site,self.g),axis=(0,1,2)).ravel()

    def _mask_below(self, site, count):
        if not count:
            return 0
        if count == len(self.levels):
            return ((1<<self.n)-1) ^ (1<<site)
        allowed = self.oo_from(site) < self.levels[count]
        allowed[site] = False
        return int.from_bytes(np.packbits(allowed, bitorder="little").tobytes(),"little")

    def fields(self, t):
        f = self.pairs["Sr-O"] + np.roll(self.pairs["Ti-O"].reshape((self.g,)*3),
                coordinates(t,self.g),axis=(0,1,2)).ravel()
        return f, self.self_cost + int(self.pairs["Sr-Ti"][t])

    def energy(self, t, oxy):
        a,b,c = map(int,oxy)
        if len({0,t,a,b,c})!=5 or min(t,a,b,c)<0 or max(t,a,b,c)>=self.n:
            raise ValueError("Invalid witness sites")
        f,base = self.fields(t)
        return int(base+f[a]+f[b]+f[c]+self.oo_from(a)[b]+self.oo_from(a)[c]+self.oo_from(b)[c])

    def decide(self, t, threshold, capture=False):
        started=perf_counter()
        if t not in self.ti:
            raise ValueError("Supply a canonical Ti representative")
        f,base = self.fields(t)
        valid=self.ids[(self.ids!=0)&(self.ids!=t)]
        stabilizer=self.maps[self.maps[:,t]==t]
        assert len(stabilizer)*self.ti[t]==48
        local_rep=stabilizer.min(axis=0)
        if not np.array_equal(f,f[local_rep]):
            raise ValueError("A fixed-Ti symmetry changed an oxygen site cost")
        reps=np.unique(local_rep[valid])
        # Lexicographic order using integer ranks avoids magnifying energy values.
        ordered=reps[np.lexsort((reps,f[reps]))]
        rank=np.zeros(self.n,dtype=int)
        rank[ordered]=np.arange(len(ordered))
        local_rank=rank[local_rep]
        first_three=valid[np.lexsort((valid,f[valid]))[:3]]
        m=self.min_pair
        root_lb=base+int(f[first_three].sum())+3*m
        report=dict(ti=t,xyz=coordinates(t,self.g),multiplicity=self.ti[t],stabilizer=len(stabilizer),
                    oxygen_orbits=len(ordered),root_lower_units=root_lb,
                    status="root" if root_lb>=threshold else "conditional_bounds",
                    first_oxygen_branches=0,second_oxygen_branches=0,
                    intersections=0,empty_intersections=0,refinements=0,counterexample=None)
        if capture:
            report["first_three"]=[{"site":int(s),"f":int(f[s])} for s in first_three]
            report["fixed_cost_units"]=base
            report["min_oo_units"]=m
        trace, best_trace = None,None
        if root_lb<threshold:
            for i, a0 in enumerate(ordered):
                a=int(a0); fa=int(f[a])
                if base+3*fa+3*m>=threshold: break
                # At least one oxygen is in a lowest-ranked orbit of the triple.
                # Rotate that oxygen to its representative with Sr and Ti fixed.
                rest=valid[(valid!=a)&(local_rank[valid]>=i)]
                if len(rest)<2: continue
                cheapest_two=np.partition(f[rest],1)[:2]
                if base+fa+int(cheapest_two.sum())+3*m>=threshold: continue
                report["first_oxygen_branches"]+=1
                R=threshold-base-fa
                rest=rest[f[rest]+int(cheapest_two.min())+3*m<R]
                if len(rest)<2: continue
                q=f[rest]+self.oo_from(a)[rest]
                keep=q+int(q.min())+m<R
                rest,q=rest[keep],q[keep]
                if len(rest)<2: continue
                perm=np.lexsort((rest,q))
                sites=rest[perm].tolist(); vals=q[perm].tolist()
                # The XOR of two prefixes gives a contiguous block of unique site IDs.
                pref=[0]
                for site in sites: pref.append(pref[-1] | (1<<site))
                for j,b in enumerate(sites[:-1]):
                    qb=vals[j]
                    if qb+vals[j+1]+m>=R: break
                    end=bisect_left(vals,R-qb-m,j+1)
                    report["second_oxygen_branches"]+=1
                    report["status"]="sets"
                    domain=pref[end]^pref[j+1]
                    stack=[(j+1,end,None)]
                    while stack:
                        lo,hi,parent=stack.pop()
                        A=pref[hi]^pref[lo]
                        limit=R-qb-vals[lo]
                        B=self.mask_below(b,bisect_left(self.levels,limit))
                        common=A&B
                        report["intersections"]+=1
                        if not common:
                            report["empty_intersections"]+=1
                            if capture and parent and (B&domain):
                                n_b=(B&domain).bit_count()
                                quality=(int(parent[:2]!=(j+1,end)), n_b, int(a!=first_three[0]), hi-lo)
                                if best_trace is None or quality<best_trace:
                                    best_trace=quality
                                    left,right=parent[:2]
                                    mid=(left+right)//2
                                    halves=[]
                                    for start,stop in ((left,mid),(mid,right)):
                                        ceiling=R-qb-vals[start]
                                        mask=self.mask_below(b,bisect_left(self.levels,ceiling))&domain
                                        group=pref[stop]^pref[start]
                                        halves.append(dict(ids=sorted(sites[start:stop]),q_min=vals[start],
                                            limit=ceiling,second_list=unpack(mask),common=unpack(group&mask)))
                                    trace=dict(a=a,b=b,fa=fa,qb=qb,domain=sites[j+1:end],
                                      block=sorted(sites[lo:hi]),q_min=vals[lo],q_max=vals[hi-1],
                                      Vbc_limit=limit,second_list=unpack(B&domain),intersection=[],
                                      parent_block=sorted(sites[parent[0]:parent[1]]),
                                      parent_q_min=vals[parent[0]],parent_q_max=vals[parent[1]-1],
                                      parent_limit=R-qb-vals[parent[0]],parent_common=unpack(parent[2]),
                                      halves=halves)
                            continue
                        if vals[lo]==vals[hi-1]:
                            c=lowest_bit(common)
                            value=self.energy(t,[a,b,c])
                            assert value<threshold
                            report["counterexample"]={"oxygen":[a,b,c],"energy_units":value}
                            report["status"]="witness"
                            break
                        report["refinements"]+=1
                        mid=(lo+hi)//2
                        rec=(lo,hi,common) if capture else None
                        stack.extend([(mid,hi,rec),(lo,mid,rec)])
                    if report["counterexample"]: break
                if report["counterexample"]: break
        if capture: report["example"]=trace
        report["seconds"]=round(perf_counter()-started,6)
        return report


def run(raw, solution, selected=None, example=2763):
    started=perf_counter()
    proof=SetProof(raw)
    if solution["grid"]!=proof.g or solution["sites"]["Sr"]!=[0] or len(solution["sites"]["Ti"])!=1:
        raise ValueError("Incompatible witness")
    witness=proof.energy(solution["sites"]["Ti"][0],solution["sites"]["O"])
    if witness!=solution["energy_units"]: raise ValueError("Witness energy mismatch")
    rows=[proof.decide(t,witness,t==example) for t in (sorted(proof.ti) if selected is None else [selected])]
    if any(r["counterexample"] is not None for r in rows):
        raise ValueError("A better placement exists; the proposed bound is false")
    copies=sum(r["multiplicity"] for r in rows)
    all_ti=copies==proof.n-1
    if all_ti: assert len(rows)==len(proof.ti)
    return dict(grid=proof.g,input_sha256=proof.sha,scope="all_ti" if all_ti else "selected_ti",
        units="integer microelectronvolts",feasible_witness=solution,threshold_units=witness,
        covered_ti_sites=copies,covered_legal_placements=copies*comb(proof.n-2,3),
        lower_bound_units=witness,global_gap_units=0 if all_ti else None,
        counts={s:sum(r["status"]==s for r in rows) for s in ["root","conditional_bounds","sets"]},
        total_intersections=sum(r["intersections"] for r in rows),rows=rows,seconds=round(perf_counter()-started,6))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--instance",type=Path,default=Path("course/in_g18/instance.json"))
    cli.add_argument("--witness",type=Path,default=Path("results/official/sol-g18.json"))
    cli.add_argument("--ti",type=int,help="restrict the search to one representative")
    cli.add_argument("--example",type=int,default=2763,help="save a worked example for this representative")
    cli.add_argument("--output",type=Path,help="write to a new file instead of stdout")
    args=cli.parse_args()
    result=run(args.instance.read_bytes(),json.loads(args.witness.read_bytes()),args.ti,args.example)
    output=json.dumps(result,indent=2,ensure_ascii=False)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf8") as fp: fp.write(output)
        print(json.dumps({k:result[k] for k in ("scope","covered_ti_sites","counts","total_intersections","seconds")}))
    else: print(output,end="")
