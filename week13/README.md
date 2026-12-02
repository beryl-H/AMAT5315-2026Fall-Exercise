# Week 13 · Challenge 5 · Crystal structure prediction

**Jiayi Huang**

The lowest energy on each supplied grid is **−158.757846 eV**. On the (18 × 18 × 18) grid the witness puts Sr at site **0**, Ti at **3087**, and O at **171, 2925, 3078**. The course server recomputed that energy. The independent lower-bound verifier and the set-intersection proof ruled out a better placement. [Grid-18 solution](results/official/sol-g18.json) · [Grid-18 proof](results/official/proof-g18.json) · [Independent checks](evidence/final-verification.txt)

## Results

U is the energy of a feasible placement. L is the lower bound. All six gaps U − L are zero. Runtime is the recorded solver time, in seconds. Peak memory is the process's peak resident size, in MiB.

| Grid | U (eV) | L (eV) | Solver time (s) | Peak memory (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | −158.757846 | −158.757846 | 0.00157 | 45.07 |
| 4 | −158.757846 | −158.757846 | 0.00129 | 45.33 |
| 6 | −158.757846 | −158.757846 | 0.01023 | 48.73 |
| 8 | −158.757846 | −158.757846 | 0.01173 | 53.57 |
| 16 | −158.757846 | −158.757846 | 0.57265 | 58.50 |
| 18 | −158.757846 | −158.757846 | 1.41766 | 58.49 |

The comparison used one search thread on an AMD Ryzen 7 8745H with WSL, GCC 13.3.0 and Node.js 22.23.2. The medians below are process wall times over five runs per method and include startup and file I/O.

| Grid | Full C++ enumeration (s) | Bounded search (s) | Ratio of medians |
| ---: | ---: | ---: | ---: |
| 6 | 0.0595 | 0.0568 | 1.05× |
| 8 | 1.4803 | 0.0681 | 21.73× |

Both methods found the same energies. Timing ranges overlap on grid 6. Grid 8 shows a clear separation. [Full timing samples](evidence/bench/measurements.csv) · [Grid-6 exhaustive result](results/official/brute-g6.json) · [Grid-8 exhaustive result](results/official/brute-g8.json)

![The grid-18 crystal and the measured runtime comparison](evidence/defense.png)

## How the proof covers the grid

Periodic translation lets us fix Sr at site 0. The input energy tables pass a cubic symmetry check, so 5,831 possible Ti sites on grid 18 reduce to 219 representatives. Fixing Ti turns the interactions of each oxygen with the two cations into a site cost. Summing the least possible costs of the unresolved terms gives a lower bound. Whenever the lower bound reaches U, the whole branch can be closed.

The additional verifier asks whether any placement lies strictly below U. It closes 141 classes with the first bound, another 60 with tighter bounds after fixing oxygen, and the last 18 using intersections of possible third-oxygen sites. The 219 classes cover 192,474,829,776,460 legal placements with Sr fixed, including symmetry equivalents. For the worked Ti site (8, 9, 9), 361 possible third sites split into two groups with empty intersections. Its own minimum is −158.526607 eV. [All 219 class records](evidence/learning-sheet/general-sets/proof-g18-all.json) · [Worked example](evidence/learning-sheet/general-sets/pilot-g18-ti2763.json) · [Independent controls](evidence/learning-sheet/general-sets/controls.json)

The conclusion covers the published discrete energy model. A finer grid adds sites. Additional oxygens also add interactions between remaining choices.

## Run and verify

Use Node.js 20 or later and Python 3 with NumPy. The complete offline replay also needs a C++17 compiler. Start in this directory. Use new output paths for the replay.

```sh
node --test test_search.cjs
python3 verify.py
python3 replay.py replay-c5
python3 evidence/learning-sheet/general-sets/prove.py --output proof-g18-replayed.json
python3 evidence/learning-sheet/general-sets/controls.py proof-g18-replayed.json controls-replayed.json
```

The verification includes a feasible but suboptimal placement, a one-µeV reporting error and a site collision. The set-intersection controls also compare all 12 representative Ti classes on grids 2 and 4 with enumeration. See the [requirements](SPEC.md) and [evidence index](RECORDS.md).

## Course API and presentation

The live reference and challenge rechecks used the course client after loading the saved course inputs. Run these in this order. The client returns PASS for the optimal reference. A challenge PASS verifies the placement and energy, with the lower-bound proof supplied separately.

```sh
python3 course/check.py c5 ref results/official/sol-g2.json
python3 course/check.py c5 challenge results/official/sol-g18.json --grid 18
```

[Reference reply](results/official/api-g2.txt) · [Challenge reply](results/official/api-g18.txt) · [English offline explorer](presentation/C5-explorer.html) · [English speaking script and Q&A](presentation/C5-Complete-English-Speaking-Script.pdf)

Pi with MiniMax generated the bounded-search kernel from a specified algorithm. Codex integrated the solver, implemented and ran independent checks, and prepared the evidence. [Kernel generation record](evidence/pi-kernel-receipt.json)

Course inputs and checkers are credited in [course/README.md](course/README.md). The model follows [Gusev et al., Nature (2023)](https://doi.org/10.1038/s41586-023-06071-y) and [ipcsp](https://github.com/lrcfmd/ipcsp).
