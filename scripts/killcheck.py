import zipfile, io, json
import pandas as pd
import numpy as np

ZIP_PATH = "../../8 - KT Item-Quality Registry - 07.08.2026/data/raw/eedi/data.zip"

z = zipfile.ZipFile(ZIP_PATH)

def rd(name, **kw):
    return pd.read_csv(io.BytesIO(z.read(name)), **kw)

tr = rd("data/train_data/train_task_1_2.csv",
        usecols=["QuestionId", "UserId", "AnswerId", "IsCorrect"])
am = rd("data/metadata/answer_metadata_task_1_2.csv",
        usecols=["AnswerId", "GroupId", "QuizId", "DateAnswered"])
am = am.dropna(subset=["AnswerId"]).drop_duplicates("AnswerId")
am["AnswerId"] = am["AnswerId"].astype("int64")
qm = rd("data/metadata/question_metadata_task_1_2.csv")
sm = rd("data/metadata/subject_metadata.csv")

df = tr.merge(am, on="AnswerId", how="left")
out = {}
out["answers_total"] = int(len(df))
out["answers_with_group"] = int(df["GroupId"].notna().sum())
out["share_with_group"] = round(out["answers_with_group"] / out["answers_total"], 4)

d = df.dropna(subset=["GroupId"]).copy()
d["GroupId"] = d["GroupId"].astype("int64")
out["n_groups"] = int(d["GroupId"].nunique())

grp_students = d.groupby("GroupId")["UserId"].nunique()
grp_answers = d.groupby("GroupId").size()
out["class_size_median"] = float(grp_students.median())
out["class_size_p25_p75"] = [float(grp_students.quantile(.25)), float(grp_students.quantile(.75))]
out["answers_per_class_median"] = float(grp_answers.median())
for smin, amin in [(10, 200), (10, 500), (15, 500), (10, 1000), (20, 1000)]:
    n = int(((grp_students >= smin) & (grp_answers >= amin)).sum())
    out[f"classes_ge{smin}students_ge{amin}answers"] = n

# topic mapping: level-2 and level-3 subjects per question
import ast
qm["subjects"] = qm["SubjectId"].apply(ast.literal_eval)
lvl = sm.set_index("SubjectId")["Level"].to_dict()
qm["lvl2"] = qm["subjects"].apply(lambda L: [s for s in L if lvl.get(s) == 2])
qm["lvl3"] = qm["subjects"].apply(lambda L: [s for s in L if lvl.get(s) == 3])
out["questions_total"] = int(len(qm))
out["questions_with_lvl3"] = int((qm["lvl3"].str.len() > 0).sum())
out["n_lvl2_subjects"] = int(sm[sm.Level == 2].shape[0])
out["n_lvl3_subjects"] = int(sm[sm.Level == 3].shape[0])

# answers per (class, lvl3 topic) for solid classes
q2t = qm.explode("lvl3").dropna(subset=["lvl3"])[["QuestionId", "lvl3"]]
solid = grp_students[(grp_students >= 10) & (grp_answers >= 500)].index
ds = d[d["GroupId"].isin(solid)].merge(q2t, on="QuestionId")
ct = ds.groupby(["GroupId", "lvl3"]).size()
out["solid_classes"] = int(len(solid))
out["class_topic_cells"] = int(len(ct))
out["cells_ge20_answers"] = int((ct >= 20).sum())
out["cells_ge50_answers"] = int((ct >= 50).sum())
topics_per_class = ct[ct >= 20].groupby("GroupId").size()
out["median_topics_ge20_per_solid_class"] = float(topics_per_class.median()) if len(topics_per_class) else 0.0
out["classes_with_ge5_topics_ge20"] = int((topics_per_class >= 5).sum())

# replication arm: tasks 3&4 group coverage
tr2 = rd("data/train_data/train_task_3_4.csv", usecols=["QuestionId", "UserId", "AnswerId", "IsCorrect"])
am2 = rd("data/metadata/answer_metadata_task_3_4.csv", usecols=["AnswerId", "GroupId"])
am2 = am2.dropna(subset=["AnswerId"]).drop_duplicates("AnswerId")
am2["AnswerId"] = am2["AnswerId"].astype("int64")
df2 = tr2.merge(am2, on="AnswerId", how="left")
d2 = df2.dropna(subset=["GroupId"])
g2s = d2.groupby("GroupId")["UserId"].nunique()
g2a = d2.groupby("GroupId").size()
out["t34_n_groups"] = int(d2["GroupId"].nunique())
out["t34_classes_ge10students_ge500answers"] = int(((g2s >= 10) & (g2a >= 500)).sum())

print(json.dumps(out, indent=1))
json.dump(out, open("../results/killcheck.json", "w"), indent=1)
