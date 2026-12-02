# Week 13 specification · Challenge 5

Find a minimum-energy arrangement of one Sr, one Ti and three O ions on the periodic cubic grid provided by AMAT5315. Occupied sites must be distinct. Compare the integer energies in microelectronvolts (µeV) exactly.

1. Validate the solver against the course reference at grid 2 before checking a challenge placement.
2. Compare complete enumeration with the bounded search on grids 6 and 8. For each tested grid, report the feasible upper bound U, proven lower bound L, runtime and peak memory.
3. Close the optimality gap on grid 16 or 18, or report the remaining gap. Retain the inputs, placement, energy, full API replies, commands and solver evidence.
4. Independently check the lower bound. Confirm the verifier can reject a valid but suboptimal placement and that the placement checker rejects a wrong reported energy or a repeated site.

The tested claim covers the published integer energy tables and discrete periodic grids. See the [C5 problem statement](https://giggleliu.github.io/AMAT5315-2026Fall/week13-challenge-5-crystal-qubo.html), [course validation guide](https://giggleliu.github.io/AMAT5315-2026Fall/week13-validation-guide.html#c5-crystal-placement-and-energy) and [Week 13 defense guidance](https://giggleliu.github.io/AMAT5315-2026Fall/about.html#projects).
