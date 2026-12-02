// Exact search on a periodic SrTiO3 grid. search.cjs is the Pi/MiniMax kernel.
'use strict';
const fs = require('node:fs');
const crypto = require('node:crypto');
const {performance} = require('node:perf_hooks');
const searchTriples = require('./search.cjs');

function requireValue(ok, message) {
  if (!ok) throw new Error(message);
}

function solve(instance) {
  const start = performance.now();
  const {grid:g, pair_energy:p, self_energy:s} = instance;
  requireValue(Number.isInteger(g) && g >= 2 && g <= 18 && g % 2 === 0, 'Unsupported grid');
  requireValue(JSON.stringify(instance.counts)==='[1,1,3]' &&
    JSON.stringify(instance.species)==='["Sr","Ti","O"]', 'Unexpected composition/order');
  const n = g**3;
  const tables = ['Sr-Ti','Sr-O','Ti-O','O-O'].map(k => p[k]);
  requireValue(s.length === 3 && tables.every(t=>t.length===n), 'Invalid table dimensions');
  // All partial sums, including bounds, have at most 15 single-energy terms.
  for (const table of [s,...tables]) {
    requireValue(table.every(v=>Number.isSafeInteger(v) && Math.abs(v)<=Number.MAX_SAFE_INTEGER/20),
      'Energy table exceeds the supported exact integer range');
  }
  const pack = (x,y,z) => (x*g+y)*g+z;
  const x = new Int16Array(n), y = new Int16Array(n), z = new Int16Array(n);
  const canonical = new Int16Array(n);
  for (let i=0;i<n;i++) {
    x[i] = Math.floor(i/(g*g)); y[i] = Math.floor(i/g)%g; z[i] = i%g;
    const folded = [x[i],y[i],z[i]].map(v=>Math.min(v,g-v)).sort((a,b)=>a-b);
    canonical[i] = pack(...folded);
  }
  const delta = Int16Array.from({length:2*g}, (_,i)=>(i+g)%g);
  const displacement = (a,b) => pack(delta[x[b]-x[a]+g],delta[y[b]-y[a]+g],delta[z[b]-z[a]+g]);
  const oo = (a,b) => p['O-O'][displacement(a,b)];
  requireValue(p['O-O'].every((v,i)=>v===oo(i,0)), 'O-O interaction lacks inversion symmetry');
  const cubic = tables.every(table=>table.every((v,i)=>v===table[canonical[i]]));
  const orbits = new Map();
  for (let t=1;t<n;t++) {
    const rep=cubic ? canonical[t] : t;
    orbits.set(rep,1+(orbits.get(rep)||0));
  }
  const h=g/2;
  let ti=pack(h,h,h), oxygen=[pack(0,h,h),pack(h,0,h),pack(h,h,0)];
  const self=s[0]+s[1]+3*s[2];
  const fieldAt = (t,o) => p['Sr-O'][o]+p['Ti-O'][displacement(t,o)];
  const seed=self+p['Sr-Ti'][ti]+oxygen.reduce((v,o)=>v+fieldAt(ti,o),0)
            +oo(oxygen[0],oxygen[1])+oo(oxygen[0],oxygen[2])+oo(oxygen[1],oxygen[2]);
  let best=seed, evaluated=0, pruned=0, direct=0;
  const minimumOO=Math.min(...p['O-O'].slice(1));
  const triplesPerTi=(n-2)*(n-3)*(n-4)/6;
  const expected=(n-1)*triplesPerTi;
  requireValue(Number.isSafeInteger(expected), 'Coverage exceeds exact integer range');
  const log=[];
  for (const [t,multiplicity] of orbits) {
    const field=new Float64Array(n);
    const sites=[];
    for (let i=1;i<n;i++) if (i!==t) {
      field[i]=fieldAt(t,i);
      sites.push(i);
    }
    sites.sort((a,b)=>field[a]-field[b]);
    const row=searchTriples(sites,field,oo,minimumOO,self+p['Sr-Ti'][t],best);
    requireValue(Number.isSafeInteger(row.evaluated) && row.evaluated>=0 &&
      Number.isSafeInteger(row.pruned) && row.pruned>=0 &&
      row.evaluated+row.pruned===triplesPerTi, 'Missing/overlapping search branches');
    if (row.best < best) {
      requireValue(Array.isArray(row.triple) && row.triple.length===3, 'Missing witness');
      best=row.best; ti=t; oxygen=row.triple;
    }
    evaluated+=multiplicity*row.evaluated; pruned+=multiplicity*row.pruned; direct+=row.evaluated;
    log.push({ti:t,multiplicity,evaluated:row.evaluated,pruned:row.pruned,best_after:best});
  }
  requireValue(evaluated+pruned===expected, 'Global coverage mismatch');
  const solution={grid:g,sites:{Sr:[0],Ti:[ti],O:oxygen},energy_units:best};
  const proof={grid:g,seed_units:seed,upper_bound_units:best,lower_bound_units:best,gap_units:0,
    cubic_symmetry:cubic,ti_orbits:orbits.size,total_placements:expected,
    orbit_weighted_evaluated:evaluated,orbit_weighted_pruned:pruned,
    direct_evaluations:direct,orbits:log,solver_seconds:(performance.now()-start)/1000,
    peak_rss_kib:process.resourceUsage().maxRSS};
  return {solution,proof};
}

if (require.main===module) {
  const [input,solutionFile,proofFile]=process.argv.slice(2);
  requireValue(input && solutionFile && proofFile, 'Usage: node solve.cjs INSTANCE SOLUTION PROOF');
  const bytes=fs.readFileSync(input);
  const {solution,proof}=solve(JSON.parse(bytes));
  proof.input_sha256=crypto.createHash('sha256').update(bytes).digest('hex');
  fs.writeFileSync(solutionFile,JSON.stringify(solution,null,2)+'\n');
  fs.writeFileSync(proofFile,JSON.stringify(proof,null,2)+'\n');
  console.log(`grid=${solution.grid} U=L=${solution.energy_units} micro-eV, covered=${proof.total_placements}`);
}
module.exports=solve;
