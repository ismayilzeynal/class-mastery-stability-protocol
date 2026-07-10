"""Round-2 additions (addendum A10): SB-pooling-order sensitivity, E1 SEM/SD +
parity mechanism, Design A undefined shares, flag denominators. -> results/round2_extras.json
"""
import os, json
import numpy as np
from split_engine import MIN_CELLS

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = {}


def pool_order_sensitivity():
    """Fisher-z(SB(r_topic)) pooled (paper) vs SB(Fisher-z(r_topic) pooled) at k=26."""
    res = {}
    for task, prefs in [("12", ["E2A", "E2B"]), ("34", ["E2A"])]:
        struct = np.load(os.path.join(DATA, f"cells_{task}_solid.npz"))
        ct = struct["cell_topic"]
        n_topics = int(ct.max()) + 1
        for pref in prefs:
            z = np.load(os.path.join(DATA, f"{pref}_{task}_solid_halves.npz"))
            idx = z["idx_26"]
            tp = ct[idx]
            d1, d2 = [], []
            for rep in range(10):
                a = z[f"a_26_{rep}"].astype(np.float64)
                b = z[f"b_26_{rep}"].astype(np.float64)
                v = ~(np.isnan(a) | np.isnan(b))
                t = tp[v]; x, y = a[v], b[v]
                n = np.bincount(t, minlength=n_topics).astype(float)
                sx = np.bincount(t, weights=x, minlength=n_topics)
                sy = np.bincount(t, weights=y, minlength=n_topics)
                sxx = np.bincount(t, weights=x * x, minlength=n_topics)
                syy = np.bincount(t, weights=y * y, minlength=n_topics)
                sxy = np.bincount(t, weights=x * y, minlength=n_topics)
                with np.errstate(invalid="ignore", divide="ignore"):
                    r = (sxy / n - sx * sy / n ** 2) / np.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2))
                ok = (n >= MIN_CELLS) & np.isfinite(r) & (np.abs(r) < 1)
                r = np.clip(r, -0.999999, 0.999999)
                # paper order: SB then Fisher pool
                sb = 2 * r / (1 + r)
                z1 = np.arctanh(np.clip(sb, -0.999999, 0.999999))
                p1 = np.tanh((z1[ok] * n[ok]).sum() / n[ok].sum())
                # alternative: Fisher pool r then SB
                z2 = np.arctanh(r)
                rp = np.tanh((z2[ok] * n[ok]).sum() / n[ok].sum())
                p2 = 2 * rp / (1 + rp)
                d1.append(p1); d2.append(p2)
            res[f"{pref}_t{task}"] = {"sb_then_pool": round(float(np.mean(d1)), 4),
                                       "pool_then_sb": round(float(np.mean(d2)), 4),
                                       "diff": round(float(np.mean(d2)) - float(np.mean(d1)), 4)}
    return res


def e1_sem():
    res = {}
    for task in ["12"]:
        z = np.load(os.path.join(DATA, f"E1B_{task}_solid_halves.npz"))
        ks = sorted({int(f.split("_")[1]) for f in z.files if f.startswith("a_")})
        res[f"t{task}"] = {}
        for k in ks:
            sems, sds = [], []
            for rep in range(10):
                a = z[f"a_{k}_{rep}"].astype(np.float64)
                b = z[f"b_{k}_{rep}"].astype(np.float64)
                v = ~(np.isnan(a) | np.isnan(b))
                if v.sum() < 100:
                    continue
                sems.append(float(np.std(a[v] - b[v]) / np.sqrt(2)))
                sds.append(float(np.std((a[v] + b[v]) / 2)))
            if sems:
                res[f"t{task}"][str(k)] = {"sem": round(float(np.mean(sems)), 4),
                                            "sd": round(float(np.mean(sds)), 4)}
    # parity mechanism: predicted k80 from SEM/SD at reference k = 26.
    # sem26 = std(a-b)/sqrt2 = SE of a HALF (13-answer) estimate; err scales ~ 1/k;
    # sd(a+b)/2 has variance SD_true^2 + err_half^2/2; r(k)=.8 needs err_k^2 = SD_true^2/4.
    e2 = json.load(open(os.path.join(RESULTS, "round1_extras.json")))["sem"]["t12"]["26"]
    sem26, sd26 = e2["sem_half_diff"], e2["between_class_sd"]
    sd_true2 = sd26 ** 2 - sem26 ** 2 / 2
    k80_pred = 13 * (sem26 ** 2) * 4 / sd_true2
    return res, {"sem26_half": sem26, "sd26": sd26, "sd_true": round(float(np.sqrt(sd_true2)), 4),
                 "k80_pred_topic": round(float(k80_pred), 1)}


def undefined_designA():
    z = np.load(os.path.join(DATA, "E2A_12_solid_halves.npz"))
    out = {}
    for k in [10, 26, 100]:
        sh = []
        for rep in range(10):
            a = z[f"a_{k}_{rep}"]
            sh.append(float(np.mean(np.isnan(a))))
        out[str(k)] = round(float(np.mean(sh)), 4)
    return out


def flag_denominators():
    import flags as FL
    res = {}
    for task in ["12", "34"]:
        z = np.load(os.path.join(DATA, f"E2B_{task}_solid_halves.npz"))
        struct = np.load(os.path.join(DATA, f"cells_{task}_solid.npz"))
        cc = struct["cell_class"]
        res[f"t{task}"] = {}
        for k in [26, 100]:
            idx = z[f"idx_{k}"]
            cls_k = cc[idx]
            a = z[f"a_{k}_0"].astype(np.float64)
            b = z[f"b_{k}_0"].astype(np.float64)
            cids, flips, jac3, _ = FL.per_class_metrics(a, b, cls_k, False)
            res[f"t{task}"][str(k)] = int(len(flips))
    return res


if __name__ == "__main__":
    OUT["pool_order"] = pool_order_sensitivity()
    e1, mech = e1_sem()
    OUT["e1_sem"] = e1
    OUT["parity_mechanism"] = mech
    OUT["undefined_designA"] = undefined_designA()
    OUT["flag_denominators"] = flag_denominators()
    with open(os.path.join(RESULTS, "round2_extras.json"), "w") as f:
        json.dump(OUT, f, indent=1)
    print(json.dumps(OUT, indent=1))
