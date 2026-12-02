"""Plot the saved grid-18 structure and measured speed comparison."""
import csv
import itertools
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
sol = json.loads((root/"results/official/sol-g18.json").read_bytes())
samples = list(csv.DictReader((root/"evidence/bench/measurements.csv").open()))
fig = plt.figure(figsize=(10.5, 4.5), layout="constrained")
ax = fig.add_subplot(121, projection="3d", proj_type="ortho")
corners = list(itertools.product([0,1], repeat=3))
for a, b in itertools.combinations(corners, 2):
    if sum(x!=y for x,y in zip(a,b)) == 1:
        ax.plot(*zip(a,b), lw=1.1, color="#778493", alpha=.8)
for species, color, size in [("Sr","#267a78",67),("Ti","#343e74",115),("O","#d67b42",70)]:
    points = []
    for site in sol["sites"][species]:
        pos = np.array(np.unravel_index(site, (sol["grid"],)*3))/sol["grid"]
        for shift in itertools.product(*[[0,1] if x==0 else [0] for x in pos]):
            points.append(pos+shift)
    ax.scatter(*np.array(points).T, s=size, color=color, depthshade=False,
               edgecolors="white", linewidths=.7, label=species)
ax.set_box_aspect([1,1,1])
ax.view_init(18, -62)
ax.set_axis_off()
ax.legend(loc="upper center", bbox_to_anchor=(.5,.02), ncol=3, frameon=False)
ax.set_title("(a)  Minimum-energy unit cell", loc="left", weight="bold")
ax.text2D(.02,.93,"Grid 18  |  Periodic copies on the boundary",transform=ax.transAxes,
          fontsize=9, color="#42515e")
ax = fig.add_subplot(122)
for offset, method, label, color in [(-.16,"brute","Exhaustive (C++)","#788592"),
                                     (.16,"pruned","Bounded search (Node)","#267a78")]:
    for i,g in enumerate([6,8]):
        values = [float(r["process_seconds"]) for r in samples if int(r["grid"])==g and r["method"]==method]
        x = i+offset
        ax.vlines(x, min(values),max(values),color=color,lw=2)
        ax.scatter(x,np.median(values),s=50,color=color,label=label if i==0 else None,zorder=3)
        ax.annotate(f"{np.median(values):.3f} s",(x,max(values)),xytext=(0,8),
                    textcoords="offset points",ha="center",fontsize=9,color=color)
ax.set_title("(b)  One-core wall time", loc="left", weight="bold")
ax.set_yscale("log"); ax.set_ylabel("Process time (s, logarithmic scale)")
ax.set_xlim(-.5,1.5); ax.set_xticks([0,1],["Grid 6","Grid 8"])
ax.margins(y=.35)
ax.grid(axis="y",which="major",alpha=.25)
ax.spines[["top","right"]].set_visible(False)
ax.legend(loc="upper left",frameon=False,fontsize=9)
figure_path = root / "evidence/defense.png"
fig.savefig(figure_path, dpi=180, bbox_inches="tight")
copyfile(figure_path, root / "results/defense.png")
