"""Round-1 reviewer-demanded analyses (addenda A2-A9 in analysis_plan.md).
Saves results/round1_extras.json (+ extra halves npz for full-k flags).
"""
import os, json
import numpy as np
import pandas as pd
import common
from split_engine import (load, run_design, rep_order, within_rank, side_of,
                          topic_pooled_r, MIN_SIDE, MIN_CELLS)

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = {}


# ---------- A2: extra-k runs for full-k (disjoint) flag convention ----------
def extra_k(task):
    cells = load(f"cells_{task}_solid")
    ks = [52, 200]
    s, m = run_design(cells, 2, ks, lambda k: cells["cell_n"] >= 2 * k, f"E2Bx_{task}_solid")
    return m


# ---------- A3: full-k flags from extra halves (per-determination k = 26, 100) ----------
def fullk_flags(task):
    import flags as FL
    z = np.load(os.path.join(DATA, f"E2Bx_{task}_solid_halves.npz"))
    struct = np.load(os.path.join(DATA, f"cells_{task}_solid.npz"))
    cell_class = struct["cell_class"]
    res = {}
    for k in [52, 200]:
        idx = z[f"idx_{k}"]
        cls_k = cell_class[idx]
        accf, accj, acct = [], [], []
        for rep in range(50):
            a = z[f"a_{k}_{rep}"].astype(np.float64)
            b = z[f"b_{k}_{rep}"].astype(np.float64)
            cids, flips, jac3, taus = FL.per_class_metrics(a, b, cls_k, rep < 10)
            if len(flips):
                accf.append(flips.mean()); accj.append(jac3.mean())
            if taus is not None and len(taus):
                acct.append(np.nanmean(taus))
        res[str(k // 2)] = {"flip": float(np.nanmean(accf)), "jac3": float(np.nanmean(accj)),
                            "tau": float(np.nanmean(acct)) if acct else None,
                            "note": f"two disjoint {k//2}-answer determinations (2k={k} drawn)"}
    return res


# ---------- A4: balanced item split sensitivity at k=26 (t12, R=10) ----------
def balanced_split():
    cells = load("cells_12_solid")
    correct = cells["correct"].astype(np.float64)
    qid, row_cell, cell_n = cells["qid"], cells["row_cell"], cells["cell_n"]
    n_cells = len(cell_n)
    cell_topic = cells["cell_topic"]
    n_topics = int(cell_topic.max()) + 1
    k = 26
    elig = cell_n >= 2 * k
    vals = {"A": [], "B": []}
    eligA = cells["cell_n"] >= 200
    for rep in range(10):
        order = rep_order(row_cell, 7, rep)
        rc_s = row_cell[order]
        rank = within_rank(rc_s, n_cells)
        cor_s, qid_s = correct[order], qid[order]
        for dname, dm in [("A", eligA), ("B", elig)]:
            mask = (rank < k) & dm[rc_s]
            rc_m, cor_m, qid_m = rc_s[mask], cor_s[mask], qid_s[mask]
            # per-cell alternating-question assignment (balanced counts, item-disjoint)
            hq = (qid_m.astype(np.uint64) * np.uint64(0x9E3779B1) + np.uint64(rep)) & np.uint64(0xFFFFFFFF)
            o2 = np.lexsort((hq, rc_m))
            rc2, cor2, q2, h2 = rc_m[o2], cor_m[o2], qid_m[o2], hq[o2]
            newq = np.r_[True, (rc2[1:] != rc2[:-1]) | (q2[1:] != q2[:-1])]
            cellstart = np.r_[True, rc2[1:] != rc2[:-1]]
            qidx = np.cumsum(newq) - 1
            qfirst = np.zeros(qidx.max() + 1, dtype=np.int64)
            np.minimum.at(qfirst, qidx, np.arange(len(qidx)))
            cell_of_q = rc2[qfirst]
            qrank_in_cell = np.zeros(len(qfirst), dtype=np.int64)
            cnt = {}
            for i, c in enumerate(cell_of_q):
                cnt[c] = cnt.get(c, -1) + 1
                qrank_in_cell[i] = cnt[c]
            side = (qrank_in_cell[qidx] % 2).astype(np.int64)
            idx2 = rc2 * 2 + side
            c2 = np.bincount(idx2, minlength=n_cells * 2).astype(np.float64)
            s2 = np.bincount(idx2, weights=cor2, minlength=n_cells * 2)
            na, nb = c2[0::2], c2[1::2]
            with np.errstate(invalid="ignore", divide="ignore"):
                a = np.where(na >= MIN_SIDE, s2[0::2] / np.maximum(na, 1), np.nan)
                b = np.where(nb >= MIN_SIDE, s2[1::2] / np.maximum(nb, 1), np.nan)
            a[~dm] = np.nan; b[~dm] = np.nan
            pooled, *_ = topic_pooled_r(a, b, cell_topic, n_topics)
            vals[dname].append(float(pooled))
    return {d: float(np.nanmean(v)) for d, v in vals.items()}


# ---------- A5: difficulty-residualized sensitivity ----------
def residualized(task="12"):
    cells = load(f"cells_{task}_solid")
    qid = cells["qid"]
    correct = cells["correct"].astype(np.float64)
    dfp = pd.DataFrame({"q": qid, "c": correct})
    pq = dfp.groupby("q")["c"].mean()
    resid = (correct - pq.reindex(qid).values).astype(np.float64)
    cells2 = dict(cells)
    cells2["correct"] = resid
    eligA = cells["cell_n"] >= 200
    import split_engine as SE
    saveR, saveMS = SE.R_REPS, SE.MIN_SIDE
    SE.R_REPS = 10
    sA, mA = SE.run_design(cells2, 8, [26, 50, 100], lambda k: eligA, f"E2Ares_{task}")
    sB, mB = SE.run_design(cells2, 9, [26, 50, 100], lambda k: cells["cell_n"] >= 2 * k, f"E2Bres_{task}")
    cc = load(f"classcells_{task}_solid")
    dfp2 = pd.DataFrame({"q": cc["qid"], "c": cc["correct"].astype(np.float64)})
    pq2 = dfp2.groupby("q")["c"].mean()
    cc2 = dict(cc)
    cc2["correct"] = (cc["correct"].astype(np.float64) - pq2.reindex(cc["qid"]).values)
    elig1 = cc["cell_n"] >= 1600
    s1, m1 = SE.run_design(cc2, 10, [25, 50, 100, 200, 400, 800], lambda k: elig1, f"E1Ares_{task}")
    SE.R_REPS = saveR
    # crossing ratio at .80 needs thresholds on residual scale: SB curve crossing computed same way
    from boot_minn import min_n_cross
    ksE2 = [26, 50, 100]
    e2c = min_n_cross(ksE2, [mA[str(k)] for k in ksE2], 0.80)
    ks1 = [25, 50, 100, 200, 400, 800]
    e1c = min_n_cross(ks1, [m1[str(k)] for k in ks1], 0.80)
    return {"E2A_resid": mA, "E2B_resid": mB, "E1A_resid": m1,
            "E80_ratio_resid": (e2c / e1c) if np.isfinite(e2c) and np.isfinite(e1c) else None}


# ---------- A5b: residualized permutation null at k=26 (P=100) ----------
def resid_null():
    import nulls as NU
    A = NU.build_arrays("12")
    dfp = pd.DataFrame({"q": A["qid"], "c": A["correct"]})
    pq = dfp.groupby("q")["c"].mean()
    A["correct"] = A["correct"] - pq.reindex(A["qid"]).values
    n_topics, n_classes = A["n_topics"], A["n_classes"]
    n_dense = n_classes * n_topics
    order_ts = np.argsort(A["ts_topic"], kind="stable")
    labels_by_topic = A["ts_class"][order_ts]
    rs = []
    for p in range(100):
        rng = np.random.default_rng(np.random.SeedSequence([42, 99, p]))
        keys = rng.random(len(A["ts_topic"]))
        order = np.lexsort((keys, A["ts_topic"]))
        new_label = np.empty(len(A["ts_topic"]), dtype=np.int32)
        new_label[order] = labels_by_topic
        cellkey = new_label[A["row_ts"]].astype(np.int64) * n_topics + A["topic_row"]
        r, *_ = NU.metrics_at_k(A["correct"], A["qid"], cellkey, n_dense, n_topics, p)
        rs.append(r)
    return {"null_r_resid_mean": float(np.nanmean(rs)), "P": 100}


# ---------- A6: per-topic reliability distribution ----------
def per_topic_dist(task="12"):
    z = np.load(os.path.join(DATA, f"E2B_{task}_solid_halves.npz"))
    struct = np.load(os.path.join(DATA, f"cells_{task}_solid.npz"))
    ct = struct["cell_topic"]
    res = {}
    for k in [26, 50]:
        idx = z[f"idx_{k}"]
        tp = ct[idx]
        n_topics = int(ct.max()) + 1
        acc = np.zeros(n_topics); cntok = np.zeros(n_topics)
        for rep in range(50):
            a = z[f"a_{k}_{rep}"].astype(np.float64)
            b = z[f"b_{k}_{rep}"].astype(np.float64)
            pooled, r, sb, ok, n = topic_pooled_r(a, b, tp, n_topics)
            acc[ok] += sb[ok]; cntok[ok] += 1
        mean_sb = np.where(cntok > 0, acc / np.maximum(cntok, 1), np.nan)
        v = mean_sb[cntok >= 25]
        res[str(k)] = {"n_topics": int(len(v)),
                       "quantiles_p5_p25_p50_p75_p95": [round(float(np.nanpercentile(v, q)), 3) for q in [5, 25, 50, 75, 95]],
                       "share_below_70": round(float(np.nanmean(v < 0.70)), 3)}
    return res


# ---------- A7: selection cascade, undefined shares, coverage, group sizes ----------
def cascade_coverage():
    out = {}
    for task in ["12", "34"]:
        resp = common.build_responses(task)
        gs = resp.groupby("GroupId")["UserId"].nunique()
        ga = resp.groupby("GroupId").size()
        solid = (gs >= 10) & (ga >= 500)
        out[f"t{task}"] = {
            "classes_total": int(len(gs)), "answers_total": int(len(resp)),
            "classes_solid": int(solid.sum()),
            "answers_solid": int(ga[solid].sum()),
            "solid_share_10_40_students": round(float(((gs >= 10) & (gs <= 40) & solid).sum() / max(solid.sum(), 1)), 3),
            "group_size_median_all": float(gs.median()),
            "group_size_iqr_all": [float(gs.quantile(.25)), float(gs.quantile(.75))],
        }
        cells = load(f"cells_{task}_solid")
        cn = cells["cell_n"]
        cls = cells["cell_class"]
        out[f"t{task}"]["cells_pct_ge25"] = round(float((cn >= 25).mean()), 3)
        out[f"t{task}"]["cells_pct_ge46"] = round(float((cn >= 46).mean()), 3)
        out[f"t{task}"]["cells_pct_ge100"] = round(float((cn >= 100).mean()), 3)
        big = cn >= 100
        per_class_big = np.bincount(cls[big], minlength=int(cls.max()) + 1)
        out[f"t{task}"]["classes_pct_ge5cells_ge100"] = round(float((per_class_big >= 5).mean()), 3)
    # undefined shares (t12, both designs, per k)
    und = {}
    for pref in ["E2A", "E2B"]:
        z = np.load(os.path.join(DATA, f"{pref}_12_solid_halves.npz"))
        ks = sorted({int(f.split("_")[1]) for f in z.files if f.startswith("a_")})
        und[pref] = {}
        for k in ks:
            sh = []
            for rep in range(10):
                a = z[f"a_{k}_{rep}"]
                sh.append(float(np.mean(np.isnan(a))))
            und[pref][str(k)] = round(float(np.mean(sh)), 4)
    out["undefined_share"] = und
    return out


# ---------- A8: SEM + between-class SD + SE<=.05 crossing; arm decomposition ----------
def sem_analysis():
    res = {}
    for task in ["12", "34"]:
        z = np.load(os.path.join(DATA, f"E2B_{task}_solid_halves.npz"))
        ks = sorted({int(f.split("_")[1]) for f in z.files if f.startswith("a_")})
        res[f"t{task}"] = {}
        for k in ks:
            sds, sems = [], []
            for rep in range(10):
                a = z[f"a_{k}_{rep}"].astype(np.float64)
                b = z[f"b_{k}_{rep}"].astype(np.float64)
                v = ~(np.isnan(a) | np.isnan(b))
                if v.sum() < 100:
                    continue
                sems.append(float(np.std((a[v] - b[v])) / np.sqrt(2)))
                sds.append(float(np.std((a[v] + b[v]) / 2)))
            if sems:
                res[f"t{task}"][str(k)] = {"sem_half_diff": round(float(np.mean(sems)), 4),
                                            "between_class_sd": round(float(np.mean(sds)), 4)}
    return res


# ---------- A9: cutoff decision consistency (mastery < .60) ----------
def cutoff_consistency():
    z = np.load(os.path.join(DATA, "E2B_12_solid_halves.npz"))
    ks = sorted({int(f.split("_")[1]) for f in z.files if f.startswith("a_")})
    res = {}
    for k in ks:
        p0s, kaps = [], []
        for rep in range(10):
            a = z[f"a_{k}_{rep}"].astype(np.float64)
            b = z[f"b_{k}_{rep}"].astype(np.float64)
            v = ~(np.isnan(a) | np.isnan(b))
            ca, cb = a[v] < 0.60, b[v] < 0.60
            p0 = float(np.mean(ca == cb))
            pe = float(np.mean(ca) * np.mean(cb) + (1 - np.mean(ca)) * (1 - np.mean(cb)))
            p0s.append(p0)
            kaps.append((p0 - pe) / (1 - pe) if pe < 1 else np.nan)
        res[str(k)] = {"p0": round(float(np.mean(p0s)), 3), "kappa": round(float(np.nanmean(kaps)), 3)}
    return res


# ---------- A10: prophecy cross-check + H3 Design B ratio + student overlap + lvl2 constant ----------
def misc():
    se = json.load(open(os.path.join(RESULTS, "split_engine_12_solid.json")))
    mA = se["E2_designA"]["mean"]
    prophecy = {}
    for k1, k2 in [(10, 20), (50, 100)]:
        r1 = mA[str(k1)]
        pred = 2 * r1 / (1 + r1)
        prophecy[f"{k1}->{k2}"] = {"pred": round(pred, 3), "obs": round(mA[str(k2)], 3),
                                    "over": round(pred - mA[str(k2)], 3)}
    zb2 = np.load(os.path.join(DATA, "bootdraws_E2B_12_solid.npz"))
    zb1 = np.load(os.path.join(DATA, "bootdraws_E1B_12_solid.npz"))
    both = np.isfinite(zb2["m80"]) & np.isfinite(zb1["m80"])
    ratio = zb2["m80"][both] / zb1["m80"][both]
    h3b = {"point": round(float(np.median(ratio)), 3),
           "ci": [round(float(np.percentile(ratio, 2.5)), 3), round(float(np.percentile(ratio, 97.5)), 3)]}
    u12 = set(common.build_responses("12")["UserId"].unique())
    u34 = set(common.build_responses("34")["UserId"].unique())
    overlap = {"t12_users": len(u12), "t34_users": len(u34), "shared_ids": len(u12 & u34)}
    ct2 = common.class_topic_long("12", "lvl2")
    resp = common.build_responses("12")
    solid = common.solid_classes(resp)
    c2 = ct2[ct2.GroupId.isin(solid)].groupby(["GroupId", "TopicId"]).size()
    lvl2_median = float(c2.median())
    return {"prophecy": prophecy, "H3_designB_ratio": h3b, "student_overlap": overlap,
            "lvl2_median_cell": lvl2_median}


if __name__ == "__main__":
    OUT["extra_k_E2B_t12"] = extra_k("12")
    OUT["extra_k_E2B_t34"] = extra_k("34")
    OUT["fullk_flags_t12"] = fullk_flags("12")
    OUT["fullk_flags_t34"] = fullk_flags("34")
    OUT["balanced_split_k26"] = balanced_split()
    OUT["residualized_t12"] = residualized("12")
    OUT["resid_null_k26"] = resid_null()
    OUT["per_topic_dist_t12"] = per_topic_dist("12")
    OUT["cascade_coverage"] = cascade_coverage()
    OUT["sem"] = sem_analysis()
    OUT["cutoff_consistency_t12"] = cutoff_consistency()
    OUT["misc"] = misc()
    with open(os.path.join(RESULTS, "round1_extras.json"), "w") as f:
        json.dump(OUT, f, indent=1)
    print(json.dumps(OUT, indent=1)[:3000])
