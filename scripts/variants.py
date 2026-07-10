"""Secondary variants (frozen plan section 3):
- TEMPORAL split of E2 (earliest half vs latest half of each k-subsample) - conservative bound
- STUDENT split of E1 vs class size m (composition stability)
"""
import os, json
import numpy as np
from split_engine import (load, rep_order, within_rank, topic_pooled_r,
                          MIN_SIDE, MIN_CELLS, K_GRID, R_REPS)

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
M_GRID = [6, 10, 16, 20, 30]


def temporal_E2(task="12", tag="solid"):
    cells = load(f"cells_{task}_{tag}")
    correct = cells["correct"].astype(np.float64)
    qid, row_cell, tns = cells["qid"], cells["row_cell"], cells["tns"]
    cell_n = cells["cell_n"]
    n_cells = len(cell_n)
    cell_topic = cells["cell_topic"]
    n_topics = int(cell_topic.max()) + 1
    out = {}
    for rep in range(R_REPS):
        order = rep_order(row_cell, 5, rep)
        rc_s = row_cell[order]
        rank = within_rank(rc_s, n_cells)
        cor_s, tns_s = correct[order], tns[order]
        for k in K_GRID:
            elig = cell_n >= 2 * k
            mask = (rank < k) & elig[rc_s]
            rc_m, cor_m, tns_m = rc_s[mask], cor_s[mask], tns_s[mask]
            o2 = np.lexsort((tns_m, rc_m))
            rc2 = rc_m[o2]
            cnt = np.bincount(rc2, minlength=n_cells)
            starts = np.r_[0, np.cumsum(cnt)[:-1]]
            wr = np.arange(len(rc2)) - starts[rc2]
            half = cnt[rc2] // 2
            side = (wr >= half).astype(np.int64)
            idx = rc2 * 2 + side
            c2 = np.bincount(idx, minlength=n_cells * 2).astype(np.float64)
            s2 = np.bincount(idx, weights=cor_m[o2], minlength=n_cells * 2)
            na, nb = c2[0::2], c2[1::2]
            with np.errstate(invalid="ignore", divide="ignore"):
                a = np.where(na > 0, s2[0::2] / np.maximum(na, 1), np.nan)
                b = np.where(nb > 0, s2[1::2] / np.maximum(nb, 1), np.nan)
            bad = ~((na >= MIN_SIDE) & (nb >= MIN_SIDE) & elig)
            a[bad] = np.nan
            b[bad] = np.nan
            pooled, *_ = topic_pooled_r(a, b, cell_topic, n_topics)
            out.setdefault(str(k), []).append(float(pooled))
    res = {k: {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v))} for k, v in out.items()}
    json.dump(res, open(os.path.join(RESULTS, f"temporal_{task}_{tag}.json"), "w"), indent=1)
    print("temporal:", {k: round(v["mean"], 3) for k, v in res.items()})


def student_split_E1(task="12", tag="solid"):
    z = load(f"classcells_{task}_{tag}")
    correct = z["correct"].astype(np.float64)
    uid, row_cell = z["uid"], z["row_cell"]
    n_classes = len(z["cell_n"])
    cu = row_cell.astype(np.int64) * (uid.max() + 1) + uid
    cu_unique, row_cu = np.unique(cu, return_inverse=True)
    cu_class = (cu_unique // (uid.max() + 1)).astype(np.int32)
    n_cu = len(cu_unique)
    students_per_class = np.bincount(cu_class, minlength=n_classes)
    order_cu = np.argsort(cu_class, kind="stable")
    starts = np.searchsorted(cu_class[order_cu], np.arange(n_classes))
    out = {}
    for rep in range(R_REPS):
        rng = np.random.default_rng(np.random.SeedSequence([42, 6, rep]))
        keys = rng.random(n_cu)
        o = np.lexsort((keys, cu_class))
        wr = np.arange(n_cu) - starts[cu_class[o]]
        rank_cu = np.empty(n_cu, dtype=np.int64)
        rank_cu[o] = wr
        for m in M_GRID:
            elig_class = students_per_class >= 2 * m
            sel = rank_cu < 2 * m
            side_cu = (rank_cu >= m).astype(np.int64)
            row_ok = sel[row_cu] & elig_class[row_cell]
            idx = row_cell[row_ok] * 2 + side_cu[row_cu[row_ok]]
            c2 = np.bincount(idx, minlength=n_classes * 2).astype(np.float64)
            s2 = np.bincount(idx, weights=correct[row_ok], minlength=n_classes * 2)
            na, nb = c2[0::2], c2[1::2]
            with np.errstate(invalid="ignore", divide="ignore"):
                a = np.where(na >= MIN_SIDE, s2[0::2] / np.maximum(na, 1), np.nan)
                b = np.where(nb >= MIN_SIDE, s2[1::2] / np.maximum(nb, 1), np.nan)
            v = ~(np.isnan(a) | np.isnan(b))
            if v.sum() >= MIN_CELLS:
                r = float(np.corrcoef(a[v], b[v])[0, 1])
                r = min(max(r, -0.999999), 0.999999)
                sb = 2 * r / (1 + r)
            else:
                sb = float("nan")
            out.setdefault(str(m), []).append(sb)
    res = {m: {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v)),
               "n_classes": int((students_per_class >= 2 * int(m)).sum())} for m, v in out.items()}
    json.dump(res, open(os.path.join(RESULTS, f"studsplit_{task}_{tag}.json"), "w"), indent=1)
    print("student-split:", {m: round(v["mean"], 3) for m, v in res.items()})


if __name__ == "__main__":
    temporal_E2("12", "solid")
    student_split_E1("12", "solid")
    temporal_E2("34", "solid")
