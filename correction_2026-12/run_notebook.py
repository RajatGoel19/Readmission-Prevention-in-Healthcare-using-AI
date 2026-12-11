# -*- coding: utf-8 -*-
"""Run the Procedia notebook's modelling cells headlessly, as published or corrected.

    python run_notebook.py published|corrected

Runs the as-published notebook's modelling cells on the frozen CMS files (set CMS_DATA to their
folder), with or without the two December 2026 fixes, in a scratch folder of its own, and writes
results.json there.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import time

MODE = sys.argv[1]
assert MODE in ("published", "corrected")
NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Readmission_Prevention_in_Healthcare_Using_AI_as_published.ipynb")
DATA = os.environ.get("CMS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # folder holding the frozen CMS CSV files
HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "run_" + MODE)
os.makedirs(RUN, exist_ok=True)
for f in ("Hospital_Readmissions.csv", "Hospital_General_Information.csv", "HCAHPS_Hospital.csv"):
    if not os.path.exists(os.path.join(RUN, f)):
        shutil.copyfile(os.path.join(DATA, f), os.path.join(RUN, f))
os.chdir(RUN)

nb = json.load(open(NB, encoding="utf-8"))
src = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}


def patch(i, old, new):
    assert src[i].count(old) == 1, (i, old[:60])
    src[i] = src[i].replace(old, new)


if MODE == "corrected":
    # 1. Keep facility IDs as text, so IDs such as 010001 keep their leading zero.
    patch(7, "pd.read_csv(path, low_memory=False)",
          "pd.read_csv(path, low_memory=False, dtype={'Facility ID': str})")
    patch(13, "df1_copy[left_on].astype(str).str.strip()",
          "df1_copy[left_on].astype(str).str.strip().str.zfill(6)")
    patch(13, "df2_copy[right_key].astype(str).str.strip()",
          "df2_copy[right_key].astype(str).str.strip().str.zfill(6)")
    # 2. A hospital with no numeric Excess Readmission Ratio has no outcome: exclude it
    #    instead of letting a missing mean become high_risk = 0.
    patch(34, "    facility['high_risk'] = (facility['mean_ratio'] >= 1).astype(int)",
          "    n_no_outcome = int(facility['mean_ratio'].isna().sum())\n"
          "    facility = facility[facility['mean_ratio'].notna()].reset_index(drop=True)\n"
          "    print(f'Hospitals without a numeric Excess Readmission Ratio excluded: {n_no_outcome}')\n"
          "    facility['high_risk'] = (facility['mean_ratio'] >= 1).astype(int)")

RUN_CELLS = [4, 7, 10, 13, 34, 36, 38, 40, 42, 44, 46]
ns = {"__name__": "__main__"}
log = io.StringIO()


def display(x, *a, **k):
    print(x.to_string() if hasattr(x, "to_string") else x)


ns["display"] = display
t0 = time.time()
for i in RUN_CELLS:
    code = src[i]
    print(f"--- cell {i} ({time.time()-t0:.0f}s)", file=sys.stderr, flush=True)
    with contextlib.redirect_stdout(log):
        print(f"\n######## cell {i}")
        exec(compile(code, f"cell{i}", "exec"), ns)

# Extra: hold-out AUC of the tuned model without the star rating, and the population.
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

out = {"mode": MODE, "seconds": round(time.time() - t0)}
md, fac = ns["master_data"], ns["facility"]
out["merged_facilities"] = int(md["Hospital_ID"].nunique())
out["modelled_hospitals"] = int(len(fac))
out["high_risk"] = int(fac["high_risk"].sum())
out["train"], out["test"] = int(len(ns["X_train"])), int(len(ns["X_test"]))
out["star_missing_modelled"] = int((fac["Hospital overall rating"].isna()).sum())
mr = ns["model_results_df"].set_index("Model")
out["cv_auc"] = {k: round(float(v), 4) for k, v in mr["ROC_AUC_Mean"].items()}
out["selected"] = ns["best_model_name"]
out["holdout_auc_selected"] = round(float(roc_auc_score(ns["y_test"], ns["y_prob"])), 4)
ab = ns["ablation_df"].set_index("Model")
out["cv_auc_no_star"] = {k: round(float(v), 4) for k, v in ab["AUC_without_rating"].items()}
bf = ns.get("baseline_final_df")
if bf is not None:
    out["holdout_table"] = {r["Model"]: round(float(r["ROC_AUC"]), 4) for _, r in bf.iterrows()}
# Tuned model refitted on the training set without the star rating, scored on the hold-out.
best = clone(ns["best_model"])
Xtr, Xte = ns["X_train"].drop(columns=["rating_cat"]), ns["X_test"].drop(columns=["rating_cat"])
pre = best.named_steps["preprocess"]
pre.transformers = [(n, t, [c for c in cols if c != "rating_cat"]) for n, t, cols in pre.transformers]
best.fit(Xtr, ns["y_train"])
out["holdout_auc_selected_no_star"] = round(float(roc_auc_score(ns["y_test"], best.predict_proba(Xte)[:, 1])), 4)
# Deployment metrics (Table 5) from the selected model's hold-out predictions.
from sklearn.metrics import average_precision_score, brier_score_loss, precision_score, recall_score, f1_score
yt, yp = ns["y_test"], ns["y_prob"]
out["pr_auc"] = round(float(average_precision_score(yt, yp)), 4)
out["brier"] = round(float(brier_score_loss(yt, yp)), 4)
out["thresholds"] = {str(t): {"precision": round(float(precision_score(yt, (yp >= t).astype(int), zero_division=0)), 3),
                              "recall": round(float(recall_score(yt, (yp >= t).astype(int))), 3),
                              "f1": round(float(f1_score(yt, (yp >= t).astype(int))), 3)} for t in (0.4, 0.5, 0.6)}
# States in the modelled sample (Section 5.6 of the paper).
state_col = [c for c in md.columns if c.startswith("State")][0]
st = md.groupby("Hospital_ID")[state_col].first()
idc = ns["id_col"]
out["states_top"] = st.loc[fac[idc]].value_counts().head(6).to_dict()
out["n_states"] = int(st.loc[fac[idc]].nunique())
# Stricter outcome thresholds (Section 5.4), with the tuned model and the same split.
from sklearn.model_selection import cross_val_score, train_test_split
sens = {}
for thr in (1.02, 1.05):
    yy = (fac["mean_ratio"] >= thr).astype(int)
    Xtr2, Xte2, ytr2, yte2 = train_test_split(ns["X"], yy, test_size=0.25, random_state=42, stratify=yy)
    m2 = clone(ns["best_model"]).fit(Xtr2, ytr2)
    sens[str(thr)] = {"prevalence": round(float(yy.mean()), 3),
                      "holdout_auc": round(float(roc_auc_score(yte2, m2.predict_proba(Xte2)[:, 1])), 4)}
out["stricter_thresholds"] = sens
json.dump(out, open(os.path.join(RUN, "results.json"), "w"), indent=1)
open(os.path.join(RUN, "log.txt"), "w", encoding="utf-8").write(log.getvalue())
print(json.dumps(out, indent=1))
