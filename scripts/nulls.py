"""Permutation-null certification (frozen: P = 200, k = 26, student-block shuffle within topic).

Students move as blocks: within each topic, the multiset of observed class labels is
randomly reassigned across the students who answered that topic. All headline metrics
at k = 26 are recomputed on each permuted dataset: pooled SB r (E2), bottom-1 flip
share, bottom-3 Jaccard. Observed values are then referenced against these nulls.
"""
import os, json
import numpy as np
import common
from split_engine import side_of, MIN_SIDE, MIN_CELLS

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
P_PERMS = 200
K = 26
MIN_TOPICS_FLAG = 5


def build_arrays(task="12"):
    ct = common.class_topic_long(task)
    resp = common.build_responses(task)
    keep = common.solid_classes(resp)
    ct = ct[ct.GroupId.isin(keep)]
    classes, class_idx = np.unique(ct["GroupId"].values, return_inverse=True)
    topics, topic_idx = np.unique(ct["TopicId"].values, return_inverse=True)
    users, user_idx = np.unique(ct["UserId"].values, return_inverse=True)
    n_t = len(topics)
    ts_key = topic_idx.astype(np.int64) * len(users) + user_idx
    ts_unique, row_ts = np.unique(ts_key, return_inverse=True)
    ts_topic = (ts_unique // len(users)).astype(np.int32)
    # observed class label of each (topic, student) block = class of its first row
    first_row = np.full(len(ts_unique), len(row_ts), dtype=np.int64)
    np.minimum.at(first_row, row_ts, np.arange(len(row_ts)))
    ts_class = class_idx[first_row].astype(np.int32)
    return {
        "correct": ct["IsCorrect"].values.astype(np.float64),
        "qid": ct["QuestionId"].values.astype(np.int32),
        "topic_row": topic_idx.astype(np.int32),
        "row_ts": row_ts.astype(np.int64),
        "ts_topic": ts_topic, "ts_class": ts_class,
        "n_classes": len(classes), "n_topics": n_t,
    }


def metrics_at_k(correct, qid, cellkey, n_cells_dense, n_topics, perm_id):
    rng = np.random.default_rng(np.random.SeedSequence([42, 99, perm_id, 1]))
    keys = rng.random(len(cellkey))
    order = np.lexsort((keys, cellkey))
    ck_s = cellkey[order]
    counts = np.bincount(ck_s, minlength=n_cells_dense)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    rank = np.arange(len(ck_s)) - starts[ck_s]
    elig = counts >= 2 * K
    mask = (rank < K) & elig[ck_s]
    side = side_of(qid[order], perm_id)
    idx = ck_s[mask] * 2 + side[mask]
    cnt = np.bincount(idx, minlength=n_cells_dense * 2).astype(np.float64)
    s = np.bincount(idx, weights=correct[order][mask], minlength=n_cells_dense * 2)
    na, nb = cnt[0::2], cnt[1::2]
    with np.errstate(invalid="ignore", divide="ignore"):
        a = s[0::2] / np.maximum(na, 1)
        b = s[1::2] / np.maximum(nb, 1)
    valid = (na >= MIN_SIDE) & (nb >= MIN_SIDE)
    cells = np.flatnonzero(valid)
    a, b = a[cells], b[cells]
    na_c, nb_c = na[cells], nb[cells]
    tpc = (cells % n_topics).astype(np.int32)
    cls = (cells // n_topics).astype(np.int32)
    # pooled SB r per topic
    n = np.bincount(tpc, minlength=n_topics).astype(np.float64)
    sx = np.bincount(tpc, weights=a, minlength=n_topics)
    sy = np.bincount(tpc, weights=b, minlength=n_topics)
    sxx = np.bincount(tpc, weights=a * a, minlength=n_topics)
    syy = np.bincount(tpc, weights=b * b, minlength=n_topics)
    sxy = np.bincount(tpc, weights=a * b, minlength=n_topics)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (sxy / n - sx * sy / n ** 2) / np.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2))
    r = np.clip(r, -0.999999, 0.999999)
    sb = 2 * r / (1 + r)
    z = np.arctanh(np.clip(sb, -0.999999, 0.999999))
    ok = (n >= MIN_CELLS) & np.isfinite(z)
    pooled = float(np.tanh((z[ok] * n[ok]).sum() / n[ok].sum())) if ok.any() else float("nan")
    # EB beta-binomial shrinkage toward topic grand mean (matching-null variant, addendum)
    tmean = np.zeros(n_topics)
    tn = np.bincount(tpc, weights=na_c + nb_c, minlength=n_topics)
    ts = np.bincount(tpc, weights=a * na_c + b * nb_c, minlength=n_topics)
    with np.errstate(invalid="ignore", divide="ignore"):
        tmean = np.where(tn > 0, ts / np.maximum(tn, 1), 0.5)
    M = 20.0  # prior strength (pseudo-answers), fixed a priori
    a_sh = (a * na_c + tmean[tpc] * M) / (na_c + M)
    b_sh = (b * nb_c + tmean[tpc] * M) / (nb_c + M)

    # flip metrics per class (raw + shrunk)
    o2 = np.argsort(cls, kind="stable")
    cls_s = cls[o2]
    st = np.flatnonzero(np.r_[True, cls_s[1:] != cls_s[:-1]])
    en = np.r_[st[1:], len(cls_s)]

    def flip_jac(av_all, bv_all):
        flips, jac = [], []
        for s0, e0 in zip(st, en):
            if e0 - s0 < MIN_TOPICS_FLAG:
                continue
            av, bv = av_all[o2][s0:e0], bv_all[o2][s0:e0]
            flips.append(int(np.argmin(av) != np.argmin(bv)))
            ka = set(np.argsort(av)[:3]); kb = set(np.argsort(bv)[:3])
            jac.append(len(ka & kb) / len(ka | kb))
        return (float(np.mean(flips)) if flips else float("nan"),
                float(np.mean(jac)) if jac else float("nan"))

    f_raw, j_raw = flip_jac(a, b)
    f_sh, j_sh = flip_jac(a_sh, b_sh)
    return pooled, f_raw, j_raw, f_sh, j_sh


def run(task="12"):
    A = build_arrays(task)
    n_topics, n_classes = A["n_topics"], A["n_classes"]
    n_dense = n_classes * n_topics
    ts_topic, ts_class = A["ts_topic"], A["ts_class"]
    order_ts = np.argsort(ts_topic, kind="stable")
    labels_by_topic = ts_class[order_ts]
    out = {"r": [], "flip": [], "jac3": [], "flip_shrunk": [], "jac3_shrunk": []}
    for p in range(P_PERMS):
        rng = np.random.default_rng(np.random.SeedSequence([42, 99, p]))
        keys = rng.random(len(ts_topic))
        order = np.lexsort((keys, ts_topic))
        new_label = np.empty(len(ts_topic), dtype=np.int32)
        new_label[order] = labels_by_topic
        cellkey = new_label[A["row_ts"]].astype(np.int64) * n_topics + A["topic_row"]
        r, f, j, fs, js = metrics_at_k(A["correct"], A["qid"], cellkey, n_dense, n_topics, p)
        out["r"].append(r); out["flip"].append(f); out["jac3"].append(j)
        out["flip_shrunk"].append(fs); out["jac3_shrunk"].append(js)
        if (p + 1) % 25 == 0:
            print(p + 1, "perms", np.nanmean(out["r"]), np.nanmean(out["flip"]))
    res = {m: {"mean": float(np.nanmean(v)), "p95": float(np.nanpercentile(v, 95)),
               "p05": float(np.nanpercentile(v, 5)), "n": len(v)} for m, v in out.items()}
    res["raw"] = out
    with open(os.path.join(RESULTS, f"nulls_{task}_solid.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "raw"}, indent=1))


if __name__ == "__main__":
    import sys
    run(sys.argv[1] if len(sys.argv) > 1 else "12")
