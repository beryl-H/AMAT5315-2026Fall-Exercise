module.exports = function searchTriples(sites, field, pair, m, base, incumbent) {
  const n = sites.length;
  let best = incumbent, triple = null, evaluated = 0, pruned = 0;
  const choose3 = x => x * (x - 1) * (x - 2) / 6;
  const choose2 = x => x * (x - 1) / 2;

  for (let i = 0; i <= n - 3; i++) {
    const a = sites[i];
    const fi = field[a];
    if (base + fi + field[sites[i + 1]] + field[sites[i + 2]] + 3 * m >= best) {
      pruned += choose3(n - i);
      break;
    }
    for (let j = i + 1; j <= n - 2; j++) {
      const b = sites[j];
      const fj = field[b];
      if (base + fi + fj + field[sites[j + 1]] + 3 * m >= best) {
        pruned += choose2(n - j);
        break;
      }
      const ab = pair(a, b);
      for (let k = j + 1; k < n; k++) {
        const c = sites[k];
        const fk = field[c];
        if (base + fi + fj + fk + ab + 2 * m >= best) {
          pruned += n - k;
          break;
        }
        const energy = base + fi + fj + fk + ab + pair(a, c) + pair(b, c);
        evaluated++;
        if (energy < best) {
          best = energy;
          triple = [a, b, c];
        }
      }
    }
  }
  return { best, triple, evaluated, pruned };
};
