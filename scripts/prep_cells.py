"""Build sorted per-cell array structures for the split engine. Cell = (class, topic) for E2/E3, class for E1."""
import os
import numpy as np
import pandas as pd
import common

OUT = os.path.join(os.path.dirname(__file__), "..", "data")


def build(task="12", min_students=10, min_answers=500, tag="solid", max_students=None, level="lvl3"):
    ct = common.class_topic_long(task, level)
    resp = common.build_responses(task)
    keep = common.solid_classes(resp, min_students, min_answers)
    if max_students is not None:
        gs = resp.groupby("GroupId")["UserId"].nunique()
        keep = np.intersect1d(keep, gs[gs <= max_students].index.values)
    ct = ct[ct.GroupId.isin(keep)].copy()
    resp = resp[resp.GroupId.isin(keep)].copy()

    # ---- E2/E3 structure: cell = (GroupId, TopicId)
    cell_key = ct.groupby(["GroupId", "TopicId"], sort=True).size().reset_index(name="n")
    cell_key["cell_id"] = np.arange(len(cell_key), dtype=np.int32)
    ct = ct.merge(cell_key[["GroupId", "TopicId", "cell_id"]], on=["GroupId", "TopicId"])
    ct = ct.sort_values("cell_id", kind="stable")
    classes, class_idx = np.unique(cell_key["GroupId"].values, return_inverse=True)
    topics, topic_idx = np.unique(cell_key["TopicId"].values, return_inverse=True)
    np.savez_compressed(
        os.path.join(OUT, f"cells_{task}_{tag}.npz"),
        correct=ct["IsCorrect"].values.astype(np.int8),
        qid=ct["QuestionId"].values.astype(np.int32),
        uid=ct["UserId"].values.astype(np.int32),
        tns=ct["DateAnswered"].values.astype("datetime64[ns]").astype(np.int64),
        row_cell=ct["cell_id"].values.astype(np.int32),
        cell_n=cell_key["n"].values.astype(np.int32),
        cell_class=class_idx.astype(np.int32),
        cell_topic=topic_idx.astype(np.int32),
        classes=classes.astype(np.int64),
        topics=topics.astype(np.int64),
    )

    # ---- E1 structure: cell = GroupId (all answers, not exploded -> use resp)
    ck = resp.groupby("GroupId", sort=True).size().reset_index(name="n")
    ck["cell_id"] = np.arange(len(ck), dtype=np.int32)
    r = resp.merge(ck[["GroupId", "cell_id"]], on="GroupId").sort_values("cell_id", kind="stable")
    np.savez_compressed(
        os.path.join(OUT, f"classcells_{task}_{tag}.npz"),
        correct=r["IsCorrect"].values.astype(np.int8),
        qid=r["QuestionId"].values.astype(np.int32),
        uid=r["UserId"].values.astype(np.int32),
        tns=r["DateAnswered"].values.astype("datetime64[ns]").astype(np.int64),
        row_cell=r["cell_id"].values.astype(np.int32),
        cell_n=ck["n"].values.astype(np.int32),
        classes=ck["GroupId"].values.astype(np.int64),
    )
    print(task, tag, "cells:", len(cell_key), "rows:", len(ct), "| classes:", len(ck), "rows:", len(r))


if __name__ == "__main__":
    build("12")
    build("34")
    build("12", min_students=5, min_answers=500, tag="s5")      # sensitivity 1
    print("done")
