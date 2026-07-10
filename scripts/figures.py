"""Publication figures (paper-9 conventions: colorblind-safe, 300 dpi, white legends)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(os.path.dirname(__file__), "..", "results", "figures")
os.makedirs(FIG, exist_ok=True)
C = {"A": "#0072B2", "B": "#E69F00", "E1": "#009E73", "t34": "#CC79A7", "null": "#666666"}


def j(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def curve(d, key):
    ks = sorted(int(k) for k in d[key]["mean"] if np.isfinite(d[key]["mean"][k]))
    return ks, [d[key]["mean"][str(k)] for k in ks]


def band(bm, key, ks):
    lo = [bm[key]["r_ci_per_k"][str(k)][0] for k in ks]
    hi = [bm[key]["r_ci_per_k"][str(k)][1] for k in ks]
    return lo, hi


def fig1():
    se, bm = j("split_engine_12_solid.json"), j("boot_minn_12_solid.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for key, lab, col in [("E2_designA", "Design A (population-constant)", C["A"]),
                          ("E2_designB", "Design B (ecological)", C["B"])]:
        ks, ys = curve(se, key)
        bk = "E2A" if "A" in key.split("design")[1] else "E2B"
        lo, hi = band(bm, bk, ks)
        ax1.plot(ks, ys, "-o", ms=4, color=col, label=lab)
        ax1.fill_between(ks, lo, hi, color=col, alpha=0.18, linewidth=0)
    ax1.axvline(26, color="#B22222", lw=0.9, ls="--")
    ax1.text(27, 0.45, "median observed\nevidence (26)", fontsize=8, color="#B22222")
    ax1.set_xscale("log")
    ax1.set_xticks([10, 20, 26, 50, 100])
    ax1.set_xticklabels([10, 20, 26, 50, 100])
    ax1.set_xlabel("Answers per topic cell (log scale)")
    ax1.set_ylabel("Split-half reliability (Spearman-Brown)")
    ax1.set_title("A. Topic mastery tile", fontsize=10)
    ax1.legend(loc="lower right", fontsize=8, framealpha=1.0, facecolor="white")
    ks, ys = curve(se, "E1_designB")
    lo, hi = band(bm, "E1B", ks)
    ax2.plot(ks, ys, "-s", ms=4, color=C["E1"], label="Design B (ecological)")
    ax2.fill_between(ks, lo, hi, color=C["E1"], alpha=0.18, linewidth=0)
    ax2.set_xscale("log")
    ax2.set_xticks([25, 50, 100, 200, 400, 800])
    ax2.set_xticklabels([25, 50, 100, 200, 400, 800])
    ax2.set_xlabel("Total answers per class (log scale)")
    ax2.set_title("B. Class-mean tile", fontsize=10)
    ax2.legend(loc="lower right", fontsize=8, framealpha=1.0, facecolor="white")
    for ax in (ax1, ax2):
        for thr in (0.70, 0.80):
            ax.axhline(thr, color="#999999", lw=0.9, ls=":")
    ax1.text(10.3, 0.705, "r = 0.70", fontsize=8, color="#555555")
    ax1.text(10.3, 0.805, "r = 0.80", fontsize=8, color="#555555")
    ax1.set_ylim(0.4, 1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_reliability_curves.png"), dpi=300)
    plt.close(fig)


def fig2():
    fl, nl = j("flags_12_solid.json"), j("nulls_12_solid.json")
    fl34 = j("flags_34_solid.json")
    ks = [10, 20, 26, 30, 50, 100]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(ks, [fl[str(k)]["flip_share_mean"] for k in ks], "-o", ms=4, color=C["A"],
            label="Bottom-1 flip share (primary arm)")
    ax.plot(ks, [fl34[str(k)]["flip_share_mean"] for k in ks], "-^", ms=4, color=C["t34"],
            label="Bottom-1 flip share (transfer arm)")
    ax.plot(ks, [fl[str(k)]["jaccard3_mean"] for k in ks], "-s", ms=4, color=C["E1"],
            label="Bottom-3 Jaccard (primary arm)")
    if nl:
        ax.axhline(nl["flip"]["mean"], color=C["null"], lw=1.1, ls="--")
        ax.text(10.2, nl["flip"]["mean"] - 0.055, f"permutation null flip = {nl['flip']['mean']:.2f} (k=26)",
                fontsize=8, color=C["null"])
        ax.axhline(nl["jac3"]["mean"], color=C["null"], lw=1.1, ls="-.")
        ax.text(28, nl["jac3"]["mean"] - 0.055, f"permutation null Jaccard = {nl['jac3']['mean']:.2f} (k=26)",
                fontsize=8, color=C["null"])
    ex = j("round1_extras.json")
    if ex:
        fk = ex["fullk_flags_t12"]
        ax.plot([26, 100], [fk["26"]["flip"], fk["100"]["flip"]], "D", ms=6, color="#000000",
                label="Bottom-1 flip, full-k disjoint convention (primary arm)")
    ax.axhline(1 / 3, color="#B22222", lw=0.9, ls=":")
    ax.text(10.2, 1 / 3 + 0.015, "H2 reference (1/3)", fontsize=8, color="#B22222")
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels(ks)
    ax.set_xlabel("Answers per topic cell (log scale)")
    ax.set_ylabel("Share / similarity")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="center right", fontsize=8, framealpha=1.0, facecolor="white")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_flag_stability.png"), dpi=300)
    plt.close(fig)


def fig3():
    ex = j("round1_extras.json")
    cc12 = ex["cascade_coverage"]["t12"]
    cc34 = ex["cascade_coverage"]["t34"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    cats = ["cells >= 25\n(provisional)", "cells >= 46\n(confident)",
            "cells >= 100\n(shortlist-grade)", "classes with >= 5\ncells >= 100"]
    v12 = [cc12["cells_pct_ge25"], cc12["cells_pct_ge46"], cc12["cells_pct_ge100"],
           cc12["classes_pct_ge5cells_ge100"]]
    v34 = [cc34["cells_pct_ge25"], cc34["cells_pct_ge46"], cc34["cells_pct_ge100"],
           cc34["classes_pct_ge5cells_ge100"]]
    x = np.arange(len(cats))
    w = 0.38
    ax.bar(x - w / 2, [v * 100 for v in v12], w, color=C["A"], label="Primary arm (t12)")
    ax.bar(x + w / 2, [v * 100 for v in v34], w, color=C["t34"], label="Transfer arm (t34)")
    for xi, v in zip(x - w / 2, v12):
        ax.text(xi, v * 100 + 1.2, f"{v*100:.0f}%", ha="center", fontsize=8)
    for xi, v in zip(x + w / 2, v34):
        ax.text(xi, v * 100 + 1.2, f"{v*100:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Share meeting the evidence threshold (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=8, framealpha=1.0, facecolor="white")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_coverage.png"), dpi=300)
    plt.close(fig)


def fig4():
    se, se34 = j("split_engine_12_solid.json"), j("split_engine_34_solid.json")
    tmp = j("temporal_12_solid.json")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ks, ys = curve(se, "E2_designA")
    ax.plot(ks, ys, "-o", ms=4, color=C["A"], label="Primary arm, random item split (Design A)")
    ks4, ys4 = curve(se34, "E2_designA")
    ax.plot(ks4, ys4, "-^", ms=4, color=C["t34"], label="Transfer arm (Design A)")
    if tmp:
        kt = sorted(int(k) for k in tmp if np.isfinite(tmp[k]["mean"]))
        ax.plot(kt, [tmp[str(k)]["mean"] for k in kt], "-s", ms=4, color=C["B"],
                label="Primary arm, temporal split (earlier vs later)")
    for thr in (0.70, 0.80):
        ax.axhline(thr, color="#999999", lw=0.9, ls=":")
        ax.text(103, thr + 0.006, f"r = {thr:.2f}", fontsize=8, color="#555555")
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 26, 50, 100])
    ax.set_xticklabels([10, 20, 26, 50, 100])
    ax.set_xlabel("Answers per topic cell (log scale)")
    ax.set_ylabel("Split-half reliability (Spearman-Brown)")
    ax.legend(loc="lower right", fontsize=8, framealpha=1.0, facecolor="white")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_replication_temporal.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("figures saved to", FIG)
