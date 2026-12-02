#!/usr/bin/env python3
"""AMAT5315 Week 13 — Thin HTTP Client for the Sealed Challenge API.

Uses only the Python 3 standard library (`urllib.request`, `json`, `argparse`).
All mathematical verification and blind ground-truth checks run on the server.

Usage:
  curl -fsSL https://amat5315.35.75.34.16.nip.io/cli.py -o check.py
  python3 check.py --help
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_SERVER = os.environ.get("AMAT5315_SERVER", "https://amat5315.35.75.34.16.nip.io")
CHALLENGES = ("c1", "c2", "c3", "c4", "c5")

EPILOG = """\
Examples:
  # Challenge 1: C_5^2 reference check (alpha = 5), then C_7^4 challenge check
  python3 check.py c1 ref ref_c1.json
  python3 check.py c1 challenge sol_c7.json --k 4

  # Challenge 2: <2,2,2> reference check (R <= 7), then <3,3,3> challenge check
  python3 check.py c2 ref ref_c2.json
  python3 check.py c2 challenge sol_333.json --dims 3,3,3

  # Challenge 3: pull syndromes, decode locally, then check against server oracle
  python3 check.py pull c3 ref ./in_ref
  python3 check.py c3 ref ref_c3.json
  python3 check.py pull c3 challenge ./in_c3 --case case3_color_d5_r3
  python3 check.py c3 challenge sol_c3.json --case case3_color_d5_r3

  # Challenge 4: count boards by the column occupied in the first row
  python3 check.py c4 ref ref_c4.json
  python3 check.py c4 challenge sol_c4.json

  # Challenge 5: solve the reference grid and then the selected finer grid
  python3 check.py pull c5 ref ./in_ref
  python3 check.py c5 ref ref_c5.json
  python3 check.py pull c5 challenge ./in_c5 --grid 4
  python3 check.py c5 challenge sol_c5.json --grid 4

Expected solution JSON schemas:
  c1 (n=5,k=2 on ref; n=7,--k 4 or 5 on challenge):
      {"mode": "primal", "codewords": [[0,0], [1,2], [2,4], [3,1], [4,3]]}  # shape (M, k) in 0..n-1
      or {"mode": "dual_circulant", "weights_by_hamming": [t1, ..., tk]}    # length k floats
  c2 (m=p=n=2, R<=7 on ref; --dims m,p,n on challenge):
      {"domain": "F2"|"Z"|"Q"|"R"|"C", "U": [[...]], "V": [[...]], "W": [[...]]}
      shapes U=(R, m*p), V=(R, p*n), W=(R, n*m). For 0<=a<m, 0<=b<p, 0<=c<n:
      U[r][a*p + b] weights A[a,b], V[r][b*n + c] weights B[b,c], W[r][c*m + a] contributes to C[a,c].
      Use "p/q" strings for "Q", and [re, im] pairs for "C".
  c3 (case1_steane_r2 on ref; --case case2_surface_d3_r3 | case3_color_d5_r3 |
      case4_surface_d5_r5 | case5_bb72_r3 | case6_bb144_r3 on challenge):
      `pull` writes problem.json, model.dem (m `error(p)` lines), detections.01 (S bitstrings of len K).
      {"posteriors": [[p0, ...], ...]}         # floats in [0, 1] for P(L_l=1|D=d), shape (S, r)
      and/or {"predictions": [[b0, ...], ...], # bits in {0, 1}, shape (S, r)
              "faults": [[e0, ...], ...]}      # optional MAP fault bits, shape (S, m)
  c4 (n=8 on ref, n=12 on challenge):
      {"by_column": [4, 8, 16, 18, 18, 16, 8, 4]}  # complete n=8 example
      Each entry counts all boards whose first-row queen occupies that column, from left to right.
  c5 (grid 2 on ref; --grid 4, 6, 8, 16 or 18 on challenge):
      Supply grid, sites (lists of occupied site indices for Sr, Ti, O) and integer energy_units.
      Challenge PASS verifies feasibility and energy. A proof of optimality needs a matching lower bound.
"""


def norm_tier(raw: str) -> str:
    t = raw.strip().lower()
    if t in ("ref", "reference"):
        return "reference"
    if t in ("ch", "open", "challenge"):
        return "challenge"
    raise SystemExit(f"Unknown tier {raw!r} (use 'ref' or 'challenge')")


def api_call(method: str, url: str, body: dict | None = None) -> dict:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    data = json.dumps(body).encode("utf-8") if body is not None else None
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=data, method=method, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                msg = json.loads(raw).get("error", raw)
            except Exception:
                msg = raw or str(exc)
            raise SystemExit(f"Server error (HTTP {exc.code}): {msg}")
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(1.0)
    raise SystemExit(f"Network error contacting {url}: {last_err}")


def cmd_pull(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="check.py pull", description="Download reference or blind problem inputs")
    ap.add_argument("challenge", choices=CHALLENGES)
    ap.add_argument("tier", help="'ref' or 'challenge'")
    ap.add_argument("out_dir", type=Path, help="Folder for problem.json and the selected track’s input files")
    ap.add_argument("--k", type=int, default=4, help="Challenge 1 power k (default: 4)")
    ap.add_argument("--dims", default="3,3,3", help="Challenge 2 dimensions m,p,n (default: 3,3,3)")
    ap.add_argument("--case", default="case3_color_d5_r3", help="Challenge 3 case name")
    ap.add_argument("--grid", type=int, choices=(4, 6, 8, 16, 18), default=4,
                    help="Challenge 5 grid points per cell edge (challenge tier)")
    ap.add_argument("--server", default=DEFAULT_SERVER)
    args = ap.parse_args(argv)

    tier = norm_tier(args.tier)
    qs = urllib.parse.urlencode(
        {"challenge": args.challenge, "tier": tier, "power_k": args.k, "dims": args.dims, "case": args.case, "grid": args.grid}
    )
    resp = api_call("GET", f"{args.server.rstrip('/')}/api/problem?{qs}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "problem.json").write_text(json.dumps(resp["problem"], indent=2) + "\n")
    wrote = ["problem.json"]
    if "instance_text" in resp:
        (args.out_dir / "instance.json").write_text(resp["instance_text"])
        wrote.append("instance.json")
    if "dem_text" in resp:
        (args.out_dir / "model.dem").write_text(resp["dem_text"])
        wrote.append("model.dem")
    if "detections_text" in resp:
        (args.out_dir / "detections.01").write_text(resp["detections_text"])
        wrote.append("detections.01")
    print(f"Saved {', '.join(wrote)} -> {args.out_dir}/")
    return 0


def cmd_check(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="check.py",
        description="AMAT5315 Week 13 — Thin HTTP Client for Challenge Verification",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("challenge", choices=CHALLENGES)
    ap.add_argument("tier", help="'ref' (small exact check) or 'challenge' (open/blind problem)")
    ap.add_argument("solution", type=Path, help="Path to your solution JSON file")
    ap.add_argument("--k", type=int, default=4, help="Challenge 1 power k for C_7^k (default: 4)")
    ap.add_argument("--dims", default="3,3,3", help="Challenge 2 dimensions m,p,n (default: 3,3,3)")
    ap.add_argument("--case", default="case3_color_d5_r3", help="Challenge 3 benchmark case")
    ap.add_argument("--grid", type=int, choices=(4, 6, 8, 16, 18), default=4,
                    help="Challenge 5 grid points per cell edge (challenge tier)")
    ap.add_argument("--server", default=DEFAULT_SERVER)
    args = ap.parse_args(argv)

    tier = norm_tier(args.tier)
    if not args.solution.is_file():
        raise SystemExit(f"File not found: {args.solution}")
    try:
        sol = json.loads(args.solution.read_text())
    except Exception as exc:
        raise SystemExit(f"Invalid JSON in {args.solution}: {exc}")

    resp = api_call(
        "POST",
        f"{args.server.rstrip('/')}/api/check",
        {
            "challenge": args.challenge,
            "tier": tier,
            "power_k": args.k,
            "dims": args.dims,
            "case": args.case,
            "grid": args.grid,
            "solution": sol,
        },
    )
    ok = bool(resp.get("passed"))
    verdict = "PASS" if ok else "FAIL"
    detail = resp.get("summary") or resp.get("error") or ""
    print(f"[{args.challenge.upper()} · {tier.upper()}] {verdict}: {detail}")
    for k, v in resp.items():
        if k not in ("summary", "passed", "valid"):
            print(f"  {k}: {v}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "pull":
        return cmd_pull(args[1:])
    return cmd_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
