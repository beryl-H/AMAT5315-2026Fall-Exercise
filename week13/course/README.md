# Course data and validation

The six compact fixtures come from the [AMAT5315 SrTiO3 dataset](https://giggleliu.github.io/AMAT5315-2026Fall/downloads/week13-crystal-qubo.zip). The course client saves the corresponding metadata and raw energy tables under `in_ref/` and `in_g*/`. The independent verifier compares the downloaded tables against the distributed fixtures under `crystal/`.

For a new download from this directory, choose unused output paths.

```sh
python3 check.py pull c5 ref fresh-ref
python3 check.py pull c5 challenge fresh-g18 --grid 18
```

The course publishes the energy convention and files in the [C5 problem statement](https://giggleliu.github.io/AMAT5315-2026Fall/week13-challenge-5-crystal-qubo.html) and the [validation guide](https://giggleliu.github.io/AMAT5315-2026Fall/week13-validation-guide.html). Upstream model and parameters are credited to [ipcsp at 21b5e45](https://github.com/lrcfmd/ipcsp/tree/21b5e45). [Upstream license](crystal/IPCSP-LICENSE)
