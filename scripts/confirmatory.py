"""Confirmatory H1-H3 (frozen analysis_plan.md section 4), Holm-corrected, one-sided.

H1: Design A E2 r(k=26) < .70          p = P_boot(r26 >= .70)
H2: flip share at k=26 > 1/3           p = P_boot(flip <= 1/3)
H3: E80(E2A)/E80(E1A) > 2              p = P_boot(ratio <= 2)
p granularity 1/1000 (B = 1000 draws); floor 0.001.
Replication (t34): criteria (a) sign, (b) CI overlap for minN70/80 of E2, (c) decision-table row within one grid step.
"""
import os, json
import numpy as np

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def p_floor(p, B=1000):
    return max(p, 1.0 / B)


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        val = (len(ps) - rank) * ps[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def run(task="12", tag="solid"):
    zE2 = np.load(os.path.join(DATA, f"bootdraws_E2A_{task}_{tag}.npz"))
    zE1 = np.load(os.path.join(DATA, f"bootdraws_E1A_{task}_{tag}.npz"))
    zflip = np.load(os.path.join(DATA, f"flipdraws_{task}_{tag}_26.npz"))

    r26 = zE2["r_26"]
    p1 = p_floor(float(np.mean(r26 >= 0.70)))
    h1_supported = p1 < 0.05

    flips = zflip["draws"]
    p2 = p_floor(float(np.mean(flips <= 1.0 / 3.0)))
    h2_supported = p2 < 0.05

    m80_e2, m80_e1 = zE2["m80"], zE1["m80"]
    both = np.isfinite(m80_e2) & np.isfinite(m80_e1)
    ratio = m80_e2[both] / m80_e1[both]
    p3 = p_floor(float(np.mean(ratio <= 2.0)))
    h3_supported = p3 < 0.05

    ps = np.array([p1, p2, p3])
    adj = holm(ps)
    out = {
        "H1": {"claim": "E2 Design A r(26) < .70", "point": float(np.mean(r26)),
               "ci": [float(np.percentile(r26, 2.5)), float(np.percentile(r26, 97.5))],
               "p_onesided": p1, "p_holm": float(adj[0]),
               "supported": bool(h1_supported and adj[0] < 0.05)},
        "H2": {"claim": "bottom-1 flip share at k=26 > 1/3", "point": float(np.mean(flips)),
               "ci": [float(np.percentile(flips, 2.5)), float(np.percentile(flips, 97.5))],
               "p_onesided": p2, "p_holm": float(adj[1]),
               "supported": bool(h2_supported and adj[1] < 0.05)},
        "H3": {"claim": "E80(topic)/E80(class mean) > 2", "point": float(np.median(ratio)),
               "ci": [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
               "p_onesided": p3, "p_holm": float(adj[2]),
               "supported": bool(h3_supported and adj[2] < 0.05),
               "n_draws_finite": int(both.sum())},
    }
    with open(os.path.join(RESULTS, f"confirmatory_{task}_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    run(*(sys.argv[1:] or ["12", "solid"]))
