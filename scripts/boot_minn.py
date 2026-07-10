"""Cluster bootstrap (over classes) CIs for r(k) curves + minimum-evidence crossings.

Frozen: B = 1000 draws, joint across the k grid, percentile CIs, log-linear
interpolation of r >= .70 / .80 crossings. Bootstrap runs on the first
BOOT_REPS split replicates (headline point estimates use all R = 50); this is
recorded as Addendum A1 in analysis_plan.md.
"""
import os, json
import numpy as np
from scipy import sparse

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
B_DRAWS = 1000
BOOT_REPS = 10
MIN_CELLS = 30
CHUNK = 200


def load_struct(task, tag):
    z = np.load(os.path.join(DATA, f"cells_{task}_{tag}.npz"))
    return z["cell_class"], z["cell_topic"], len(z["classes"]), int(z["cell_topic"].max()) + 1


def draws_matrix(n_classes, seed_tag):
    rng = np.random.default_rng(np.random.SeedSequence([42, 77, seed_tag]))
    idx = rng.integers(0, n_classes, size=(B_DRAWS, n_classes))
    W = np.zeros((B_DRAWS, n_classes), dtype=np.float32)
    for d in range(B_DRAWS):
        np.add.at(W[d], idx[d], 1.0)
    return W


def pooled_r_draws(a, b, topic, cls, W, n_topics):
    """Per-draw Fisher-pooled SB r across topics (weighted, pairwise-complete)."""
    v = ~(np.isnan(a) | np.isnan(b))
    if v.sum() == 0:
        return np.full(W.shape[0], np.nan)
    a, b, topic, cls = a[v], b[v], topic[v], cls[v]
    T = np.stack([np.ones_like(a), a, b, a * a, b * b, a * b], axis=1).astype(np.float32)
    Bt = sparse.csr_matrix((np.ones(len(topic), dtype=np.float32),
                            (topic, np.arange(len(topic)))), shape=(n_topics, len(topic)))
    out = np.empty(W.shape[0], dtype=np.float64)
    for lo in range(0, W.shape[0], CHUNK):
        Wc = W[lo:lo + CHUNK][:, cls]                       # (chunk, cells)
        sums = np.stack([(Bt @ (T[:, i][None, :] * Wc).T).T for i in range(6)], axis=2)
        n, sa, sb2, saa, sbb, sab = [sums[:, :, i] for i in range(6)]   # each (chunk, topics)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = sab / n - (sa / n) * (sb2 / n)
            va = saa / n - (sa / n) ** 2
            vb = sbb / n - (sb2 / n) ** 2
            r = cov / np.sqrt(va * vb)
        r = np.clip(r, -0.999999, 0.999999)
        sb_ = 2 * r / (1 + r)
        z = np.arctanh(np.clip(sb_, -0.999999, 0.999999))
        ok = (n >= MIN_CELLS) & np.isfinite(z)
        wz = np.where(ok, z * n, 0.0)
        out[lo + np.arange(Wc.shape[0])] = np.tanh(wz.sum(1) / np.where(ok, n, 0.0).sum(1))
    return out


def single_r_draws(a, b, cls, W):
    v = ~(np.isnan(a) | np.isnan(b))
    a, b, cls = a[v], b[v], cls[v]
    Wv = W[:, cls]
    n = Wv.sum(1)
    sa = Wv @ a; sb2 = Wv @ b
    saa = Wv @ (a * a); sbb = Wv @ (b * b); sab = Wv @ (a * b)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sab / n - (sa / n) * (sb2 / n)
        va = saa / n - (sa / n) ** 2
        vb = sbb / n - (sb2 / n) ** 2
        r = np.clip(cov / np.sqrt(va * vb), -0.999999, 0.999999)
    return 2 * r / (1 + r)


def min_n_cross(ks, rs, thr):
    """Log-linear interpolation of first crossing; > max(k) -> inf."""
    ks = np.asarray(ks, float); rs = np.asarray(rs, float)
    ok = np.isfinite(rs)
    ks, rs = ks[ok], rs[ok]
    if len(ks) == 0:
        return float("nan")
    if rs[0] >= thr:
        return float(ks[0])
    above = np.where(rs >= thr)[0]
    if len(above) == 0:
        return float("inf")
    j = above[0]
    x0, x1 = np.log(ks[j - 1]), np.log(ks[j])
    y0, y1 = rs[j - 1], rs[j]
    return float(np.exp(x0 + (thr - y0) * (x1 - x0) / (y1 - y0)))


def run(task="12", tag="solid"):
    cell_class, cell_topic, n_classes, n_topics = load_struct(task, tag)
    W = draws_matrix(n_classes, 1)
    out = {}
    for prefix, topic_mode, grid_key in [("E2A", True, "k"), ("E2B", True, "k"),
                                          ("E1A", False, "budget"), ("E1B", False, "budget")]:
        z = np.load(os.path.join(DATA, f"{prefix}_{task}_{tag}_halves.npz"))
        ks = sorted({int(f.split("_")[1]) for f in z.files if f.startswith("a_")})
        draws_by_k = {}
        for k in ks:
            idx = z[f"idx_{k}"]
            cls_k = cell_class[idx] if topic_mode else idx
            top_k = cell_topic[idx] if topic_mode else None
            acc = np.zeros(B_DRAWS)
            used = 0
            for rep in range(BOOT_REPS):
                a = z[f"a_{k}_{rep}"].astype(np.float64)
                b = z[f"b_{k}_{rep}"].astype(np.float64)
                if topic_mode:
                    acc += pooled_r_draws(a, b, top_k, cls_k, W, n_topics)
                else:
                    acc += single_r_draws(a, b, cls_k, W)
                used += 1
            draws_by_k[k] = acc / used
        karr = np.array(ks, float)
        mat = np.stack([draws_by_k[k] for k in ks], axis=1)   # (draws, k)
        m70 = np.array([min_n_cross(karr, mat[d], 0.70) for d in range(B_DRAWS)])
        m80 = np.array([min_n_cross(karr, mat[d], 0.80) for d in range(B_DRAWS)])

        def pct(x):
            fin = x[np.isfinite(x)]
            if len(fin) < B_DRAWS * 0.5:
                return [None, None]
            return [float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))]

        out[prefix] = {
            "r_ci_per_k": {str(k): [float(np.percentile(draws_by_k[k], 2.5)),
                                     float(np.percentile(draws_by_k[k], 97.5))] for k in ks},
            "minN70_ci": pct(m70), "minN80_ci": pct(m80),
            "minN70_inf_share": float(np.mean(~np.isfinite(m70))),
            "minN80_inf_share": float(np.mean(~np.isfinite(m80))),
            "boot_reps": BOOT_REPS,
        }
        np.savez_compressed(os.path.join(DATA, f"bootdraws_{prefix}_{task}_{tag}.npz"),
                            m70=m70, m80=m80,
                            **{f"r_{k}": draws_by_k[k] for k in ks})
        print(prefix, "done")
    with open(os.path.join(RESULTS, f"boot_minn_{task}_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("saved")


if __name__ == "__main__":
    import sys
    run(*(sys.argv[1:] or ["12", "solid"]))
