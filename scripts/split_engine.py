"""Split-half reliability engine for class-level report elements.

Frozen spec (analysis_plan.md):
- item split-half: questions assigned to sides by (rep, qid) hash -> parallel half-forms
- E2: per-topic across-class Pearson on half-mastery, SB-corrected, Fisher-z pooled (topics >= MIN_CELLS)
- Design A: cells >= 200 answers, k grid; Design B: per-k eligibility (cells >= 2k)
- E1: cell = class, budget grid
- E3/E4: per class bottom-1 flip, bottom-3 Jaccard, Kendall tau (tau on first TAU_REPS reps)
- R = 50 reps, master seed 42, child seeds SeedSequence([42, design, k, rep])
- halves valid if both sides have >= 3 answers
"""
import os, json
import numpy as np

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
K_GRID = [5, 10, 20, 26, 30, 50, 100]
BUDGET_GRID = [25, 50, 100, 200, 400, 800]
R_REPS = 50
TAU_REPS = 10
MIN_CELLS = 30
MIN_SIDE = 3
MIN_TOPICS_FLAG = 5


def load(name):
    z = np.load(os.path.join(DATA, name + ".npz"))
    return {k: z[k] for k in z.files}


def seg_starts(row_cell, n_cells):
    return np.searchsorted(row_cell, np.arange(n_cells))


def rep_order(row_cell, design_tag, rep):
    rng = np.random.default_rng(np.random.SeedSequence([42, design_tag, rep]))
    keys = rng.random(len(row_cell))
    order = np.lexsort((keys, row_cell))
    return order


def within_rank(row_cell_sorted, n_cells):
    starts = seg_starts(row_cell_sorted, n_cells)
    return np.arange(len(row_cell_sorted)) - starts[row_cell_sorted]


def side_of(qid, rep):
    h = (qid.astype(np.uint64) * np.uint64(2654435761) + np.uint64(rep) * np.uint64(0x9E3779B9)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(16)
    h *= np.uint64(0x45D9F3B)
    h ^= h >> np.uint64(16)
    return (h & np.uint64(1)).astype(np.int8)


def half_mastery(correct, qid, row_cell, mask_rows, n_cells, rep):
    """Return per-cell (a, b, na, nb) under row mask."""
    side = side_of(qid, rep)
    idx = row_cell[mask_rows] * 2 + side[mask_rows]
    cnt = np.bincount(idx, minlength=n_cells * 2).astype(np.float64)
    s = np.bincount(idx, weights=correct[mask_rows], minlength=n_cells * 2)
    na, nb = cnt[0::2], cnt[1::2]
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(na > 0, s[0::2] / np.maximum(na, 1), np.nan)
        b = np.where(nb > 0, s[1::2] / np.maximum(nb, 1), np.nan)
    valid = (na >= MIN_SIDE) & (nb >= MIN_SIDE)
    a[~valid] = np.nan
    b[~valid] = np.nan
    return a, b


def topic_pooled_r(a, b, cell_topic, n_topics):
    """Per-topic Pearson across cells (pairwise-complete), SB, Fisher-z pooled."""
    v = ~(np.isnan(a) | np.isnan(b))
    t = cell_topic[v]
    x, y = a[v], b[v]
    n = np.bincount(t, minlength=n_topics).astype(np.float64)
    sx = np.bincount(t, weights=x, minlength=n_topics)
    sy = np.bincount(t, weights=y, minlength=n_topics)
    sxx = np.bincount(t, weights=x * x, minlength=n_topics)
    syy = np.bincount(t, weights=y * y, minlength=n_topics)
    sxy = np.bincount(t, weights=x * y, minlength=n_topics)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy / n - (sx / n) * (sy / n)
        vx = sxx / n - (sx / n) ** 2
        vy = syy / n - (sy / n) ** 2
        r = cov / np.sqrt(vx * vy)
    ok = (n >= MIN_CELLS) & np.isfinite(r) & (np.abs(r) < 1)
    r = np.clip(r, -0.999999, 0.999999)
    sb = 2 * r / (1 + r)
    zsb = np.arctanh(np.clip(sb, -0.999999, 0.999999))
    w = n * ok
    pooled_sb = np.tanh((zsb[ok] * n[ok]).sum() / n[ok].sum()) if ok.any() else np.nan
    return pooled_sb, r, sb, ok, n


def run_design(cells, design_tag, k_grid, per_k_eligible, out_prefix):
    """Generic engine over (rep, k). Saves compact per-rep half matrices (eligible cells only) + summary."""
    correct = cells["correct"].astype(np.float64)
    qid, row_cell = cells["qid"], cells["row_cell"]
    cell_n = cells["cell_n"]
    n_cells = len(cell_n)
    cell_topic = cells.get("cell_topic")
    n_topics = int(cell_topic.max()) + 1 if cell_topic is not None else 0
    elig_idx = {k: np.flatnonzero(per_k_eligible(k)) for k in k_grid}
    elig_bool = {k: per_k_eligible(k) for k in k_grid}
    summary = {}
    halves_store = {f"idx_{k}": elig_idx[k].astype(np.int32) for k in k_grid}
    for rep in range(R_REPS):
        order = rep_order(row_cell, design_tag, rep)
        rc_s = row_cell[order]
        rank = within_rank(rc_s, n_cells)
        cor_s, qid_s = correct[order], qid[order]
        for k in k_grid:
            elig = elig_bool[k]
            mask = (rank < k) & elig[rc_s]
            a, b = half_mastery(cor_s, qid_s, rc_s, mask, n_cells, rep)
            a[~elig] = np.nan
            b[~elig] = np.nan
            if cell_topic is not None:
                pooled, *_ = topic_pooled_r(a, b, cell_topic, n_topics)
            else:
                v = ~(np.isnan(a) | np.isnan(b))
                if v.sum() >= MIN_CELLS:
                    r = float(np.corrcoef(a[v], b[v])[0, 1])
                    r = min(max(r, -0.999999), 0.999999)
                    pooled = 2 * r / (1 + r)
                else:
                    pooled = float("nan")
            summary.setdefault(str(k), []).append(float(pooled))
            halves_store[f"a_{k}_{rep}"] = a[elig_idx[k]].astype(np.float32)
            halves_store[f"b_{k}_{rep}"] = b[elig_idx[k]].astype(np.float32)
    np.savez(os.path.join(DATA, out_prefix + "_halves.npz"), **halves_store)
    means = {k: float(np.nanmean(v)) for k, v in summary.items()}
    return summary, means


def main(task="12", tag="solid"):
    os.makedirs(RESULTS, exist_ok=True)
    cells = load(f"cells_{task}_{tag}")
    ccells = load(f"classcells_{task}_{tag}")
    out = {}

    # Design A: population-constant, cells >= 200
    eligA = cells["cell_n"] >= 200
    sA, mA = run_design(cells, 1, K_GRID, lambda k: eligA, f"E2A_{task}_{tag}")
    out["E2_designA"] = {"per_rep": sA, "mean": mA, "n_cells": int(eligA.sum())}

    # Design B: ecological, cells >= 2k
    sB, mB = run_design(cells, 2, K_GRID, lambda k: cells["cell_n"] >= 2 * k, f"E2B_{task}_{tag}")
    out["E2_designB"] = {"per_rep": sB, "mean": mB,
                         "n_cells_per_k": {str(k): int((cells["cell_n"] >= 2 * k).sum()) for k in K_GRID}}

    # E1: class mean, budget grid, Design A analog (classes >= 1600) + B (>= 2*budget)
    eligA1 = ccells["cell_n"] >= 2 * max(BUDGET_GRID)
    s1A, m1A = run_design(ccells, 3, BUDGET_GRID, lambda k: eligA1, f"E1A_{task}_{tag}")
    out["E1_designA"] = {"per_rep": s1A, "mean": m1A, "n_classes": int(eligA1.sum())}
    s1B, m1B = run_design(ccells, 4, BUDGET_GRID, lambda k: ccells["cell_n"] >= 2 * k, f"E1B_{task}_{tag}")
    out["E1_designB"] = {"per_rep": s1B, "mean": m1B,
                         "n_classes_per_k": {str(k): int((ccells["cell_n"] >= 2 * k).sum()) for k in BUDGET_GRID}}

    with open(os.path.join(RESULTS, f"split_engine_{task}_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"E2_A_mean": mA, "E2_B_mean": mB, "E1_A_mean": m1A, "E1_B_mean": m1B}, indent=1))


if __name__ == "__main__":
    import sys
    main(*(sys.argv[1:] or ["12", "solid"]))
