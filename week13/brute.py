"""Run the independent single-core C++ baseline against a course input."""
import argparse
import json
import math
import subprocess
from pathlib import Path

def encode(data):
    self_term = sum(x*y for x, y in zip(data["counts"], data["self_energy"]))
    lines = [str(data["grid"]), str(self_term)]
    for pair in ["Sr-Ti", "Sr-O", "Ti-O", "O-O"]:
        lines.append(" ".join(map(str, data["pair_energy"][pair])))
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("instance", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, default=Path("build/brute"))
    args = p.parse_args()
    data = json.loads(args.instance.read_bytes())
    g = data["grid"]
    proc = subprocess.run([args.binary.resolve()], input=encode(data),
                          text=True, capture_output=True, check=True)
    result = json.loads(proc.stdout)
    expected = (g**3-1) * math.comb(g**3-2, 3)
    if result["enumerated"] != expected:
        raise ValueError(f"Count mismatch: expected {expected}")
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(proc.stdout.strip())
