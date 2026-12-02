'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const search = require('./search.cjs');
const solve = require('./solve.cjs');

test('Pruning matches exhaustive triples with signed, non-monotone pair energies', () => {
  let state=18315;
  const rand = () => ((state=(Math.imul(state,1664525)+1013904223)>>>0)%41)-20;
  for (let trial=0;trial<80;trial++) {
    const n=3+(trial%14), fields=Array.from({length:n},rand);
    const sites=Array.from(fields.keys()).sort((a,b)=>fields[a]-fields[b]);
    const edges=Array.from({length:n},()=>Array(n).fill(0));
    let m=Infinity;
    for (let a=0;a<n;a++) for (let b=a+1;b<n;b++) {
      edges[a][b]=edges[b][a]=rand(); m=Math.min(m,edges[a][b]);
    }
    const pair=(a,b)=>edges[a][b], base=rand(), incumbent=rand()*3;
    const energy=(a,b,c)=>base+fields[a]+fields[b]+fields[c]+pair(a,b)+pair(a,c)+pair(b,c);
    let expected=incumbent;
    for (let a=0;a<n;a++) for (let b=a+1;b<n;b++) for (let c=b+1;c<n;c++)
      expected=Math.min(expected,energy(a,b,c));
    const got=search(sites,fields,pair,m,base,incumbent);
    assert.equal(got.best,expected);
    assert.equal(got.evaluated+got.pruned,n*(n-1)*(n-2)/6);
    if (expected<incumbent) assert.equal(energy(...got.triple),expected);
  }
});

test('An asymmetric grid can improve the starting perovskite', () => {
  const table=()=>Array(8).fill(0);
  const p={'Sr-Ti':table(),'Ti-O':table(),'Sr-O':table(),'O-O':table()};
  p['Sr-Ti'][1]=-145;
  const data={grid:2,species:['Sr','Ti','O'],counts:[1,1,3],self_energy:[0,0,0],pair_energy:p};
  const {solution,proof}=solve(data);
  assert.equal(proof.cubic_symmetry,false);
  assert.equal(proof.seed_units,0);
  assert.equal(proof.total_placements,140);
  assert.equal(solution.energy_units,-145);
  assert.deepEqual(solution.sites.Ti,[1]);
});
