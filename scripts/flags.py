"""E3/E4: weakest-topic flag stability from the stored E2B halves.

Per (rep, k): classes with >= MIN_TOPICS_FLAG valid topic cells; bottom-1 flip
indicator (half A argmin != half B argmin), bottom-3 Jaccard, Kendall tau
(tau on first TAU_REPS reps). Cluster bootstrap over classes for CIs.
"""
import os, json
import numpy as np
from scipy.stats import kendalltau

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
R_REPS = 50
TAU_REPS = 10
MIN_TOPICS_FLAG = 5
B_DRAWS = 1000


def per_class_metrics(a, b, cls, want_tau):
    order = np.argsort(cls, kind="stable")
    cls_s, a_s, b_s = cls[order], a[order], b[order]
    starts = np.flatnonzero(np.r_[True, cls_s[1:] != cls_s[:-1]])
    ends = np.r_[starts[1:], len(cls_s)]
    out_cls, flips, jac3, taus = [], [], [], []
    for s, e in zip(starts, ends):
        av, bv = a_s[s:e], b_s[s:e]
        v = ~(np.isnan(av) | np.isnan(bv))
        if v.sum() < MIN_TOPICS_FLAG:
            continue
        av, bv = av[v], bv[v]
        out_cls.append(cls_s[s])
        flips.append(int(np.argmin(av) != np.argmin(bv)))
        ka = set(np.argsort(av)[:3]); kb = set(np.argsort(bv)[:3])
        jac3.append(len(ka & kb) / len(ka | kb))
        if want_tau:
            t = kendalltau(av, bv).statistic
            taus.append(t if np.isfinite(t) else np.nan)
    return (np.array(out_cls), np.array(flips, float), np.array(jac3, float),
            np.array(taus, float) if want_tau else None)


def boot_mean(values, cls_ids, n_classes, seed_tag):
    rng = np.random.default_rng(np.random.SeedSequence([42, 88, seed_tag]))
    per_class = {}
    for c, v in zip(cls_ids, values):
        per_class.setdefault(c, []).append(v)
    keys = np.array(sorted(per_class))
    means = np.array([np.nanmean(per_class[c]) for c in keys])
    draws = rng.integers(0, len(keys), size=(B_DRAWS, len(keys)))
    stat = np.nanmean(means[draws], axis=1)
    return [float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))], stat


def run(task="12", tag="solid"):
    z = np.load(os.path.join(DATA, f"E2B_{task}_{tag}_halves.npz"))
    struct = np.load(os.path.join(DATA, f"cells_{task}_{tag}.npz"))
    cell_class = struct["cell_class"]
    ks = sorted({int(f.split("_")[1]) for f in z.files if f.startswith("a_")})
    out = {}
    for k in ks:
        idx = z[f"idx_{k}"]
        cls_k = cell_class[idx]
        acc = {"flip": [], "jac3": [], "tau": [], "cls_flip": [], "cls_all": []}
        for rep in range(R_REPS):
            a = z[f"a_{k}_{rep}"].astype(np.float64)
            b = z[f"b_{k}_{rep}"].astype(np.float64)
            cids, flips, jac3, taus = per_class_metrics(a, b, cls_k, rep < TAU_REPS)
            acc["flip"].append(flips.mean() if len(flips) else np.nan)
            acc["jac3"].append(jac3.mean() if len(jac3) else np.nan)
            if taus is not None and len(taus):
                acc["tau"].append(np.nanmean(taus))
            acc["cls_flip"].extend(flips)
            acc["cls_all"].extend(cids)
        n_classes = int(cell_class.max()) + 1
        ci, stat_draws = boot_mean(np.array(acc["cls_flip"]), np.array(acc["cls_all"]),
                                   n_classes, k)
        np.savez_compressed(os.path.join(DATA, f"flipdraws_{task}_{tag}_{k}.npz"), draws=stat_draws)
        out[str(k)] = {
            "flip_share_mean": float(np.nanmean(acc["flip"])),
            "flip_share_ci": ci,
            "jaccard3_mean": float(np.nanmean(acc["jac3"])),
            "kendall_tau_mean": float(np.nanmean(acc["tau"])) if acc["tau"] else None,
            "eligible_classes_mean": float(np.mean([len(set(acc["cls_all"]))])),
        }
        print(k, out[str(k)]["flip_share_mean"], out[str(k)]["jaccard3_mean"])
    with open(os.path.join(RESULTS, f"flags_{task}_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("saved")


if __name__ == "__main__":
    import sys
    run(*(sys.argv[1:] or ["12", "solid"]))
