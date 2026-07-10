import zipfile, io, os, ast
import pandas as pd
import numpy as np

ZIP_PATH = os.path.join(os.path.dirname(__file__), "..", "..",
                        "8 - KT Item-Quality Registry - 07.08.2026", "data", "raw", "eedi", "data.zip")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

TASK_FILES = {
    "12": ("data/train_data/train_task_1_2.csv", "data/metadata/answer_metadata_task_1_2.csv",
           "data/metadata/question_metadata_task_1_2.csv"),
    "34": ("data/train_data/train_task_3_4.csv", "data/metadata/answer_metadata_task_3_4.csv",
           "data/metadata/question_metadata_task_3_4.csv"),
}


def _read(z, name, **kw):
    return pd.read_csv(io.BytesIO(z.read(name)), **kw)


def subject_maps(z=None):
    close = False
    if z is None:
        z = zipfile.ZipFile(ZIP_PATH)
        close = True
    sm = _read(z, "data/metadata/subject_metadata.csv")
    if close:
        z.close()
    lvl = sm.set_index("SubjectId")["Level"].to_dict()
    name = sm.set_index("SubjectId")["Name"].to_dict()
    parent = sm.set_index("SubjectId")["ParentId"].to_dict()
    return lvl, name, parent


def question_topics(task="12"):
    z = zipfile.ZipFile(ZIP_PATH)
    qm = _read(z, TASK_FILES[task][2])
    lvl, _, _ = subject_maps(z)
    z.close()
    qm["subjects"] = qm["SubjectId"].apply(ast.literal_eval)
    qm["lvl3"] = qm["subjects"].apply(lambda L: [s for s in L if lvl.get(s) == 3])
    qm["lvl2"] = qm["subjects"].apply(lambda L: [s for s in L if lvl.get(s) == 2])
    return qm[["QuestionId", "lvl2", "lvl3"]]


def build_responses(task="12"):
    os.makedirs(DATA_DIR, exist_ok=True)
    cache = os.path.join(DATA_DIR, f"responses_{task}.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    z = zipfile.ZipFile(ZIP_PATH)
    tr = _read(z, TASK_FILES[task][0],
               usecols=["QuestionId", "UserId", "AnswerId", "IsCorrect"])
    am = _read(z, TASK_FILES[task][1],
               usecols=["AnswerId", "GroupId", "QuizId", "DateAnswered"],
               parse_dates=["DateAnswered"])
    z.close()
    am = am.dropna(subset=["AnswerId"]).drop_duplicates("AnswerId")
    am["AnswerId"] = am["AnswerId"].astype("int64")
    df = tr.merge(am, on="AnswerId", how="inner")
    df = df.dropna(subset=["GroupId"])
    df["GroupId"] = df["GroupId"].astype("int64")
    df = df.astype({"QuestionId": "int32", "UserId": "int32", "IsCorrect": "int8"})
    df.to_parquet(cache, index=False)
    return df


def class_topic_long(task="12", level="lvl3"):
    """Long table: one row per answer with a single topic id (exploded)."""
    cache = os.path.join(DATA_DIR, f"ct_long_{task}_{level}.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    df = build_responses(task)
    qt = question_topics(task).explode(level).dropna(subset=[level])
    qt = qt.rename(columns={level: "TopicId"})[["QuestionId", "TopicId"]]
    qt["TopicId"] = qt["TopicId"].astype("int32")
    out = df.merge(qt, on="QuestionId", how="inner")
    out.to_parquet(cache, index=False)
    return out


def solid_classes(df, min_students=10, min_answers=500):
    gs = df.groupby("GroupId")["UserId"].nunique()
    ga = df.groupby("GroupId").size()
    return gs[(gs >= min_students) & (ga >= min_answers)].index.values
