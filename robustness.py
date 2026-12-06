"""Cross-fold robustness and annotation-agreement analysis of a fixed reference model."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from train import DEFAULT_DATA, LABELS, NAMES, ROOT, load_data, make_models, normalise


def annotation_agreement(path):
    raw=pd.read_csv(path)
    counts=["hate_speech","offensive_language","neither"]
    if not set(counts+["count","tweet"]).issubset(raw.columns):
        raise ValueError("Missing source annotation fields.")
    votes=raw[counts].apply(pd.to_numeric,errors="coerce")
    total=pd.to_numeric(raw["count"],errors="coerce")
    valid=(votes.notna().all(axis=1)&votes.ge(0).all(axis=1)&
           total.gt(0)&votes.sum(axis=1).eq(total))
    raw=raw.loc[valid & raw["tweet"].notna()].copy()
    raw["text"]=raw["tweet"].astype(str).map(normalise)
    raw["agreement"]=(votes.max(axis=1)/total).loc[raw.index]
    # Use minimum agreement among duplicate annotations, not raw annotation fields as features.
    return raw.groupby("text")["agreement"].min()


def run(path,output):
    frame,counts=load_data(path)
    splits=StratifiedKFold(n_splits=5,shuffle=True,random_state=2026)
    labels=frame["label"].to_numpy()
    predictions=np.full(len(frame),-1)
    folds=[]
    for k,(train,test) in enumerate(splits.split(frame["text"],labels),1):
        # Fixed reference specification: no selection on these fold outcomes.
        model=make_models()["balanced_word_character"]
        model.fit(frame.iloc[train]["text"],labels[train])
        p=model.predict(frame.iloc[test]["text"])
        predictions[test]=p
        folds.append({"fold":k,"n":len(test),"macro_f1":float(f1_score(labels[test],p,labels=LABELS,average="macro"))})
    assert np.all(predictions>=0)
    agreement=frame["text"].map(annotation_agreement(path))
    length=frame["text"].str.split().str.len()
    slices={}
    masks={"unanimous":agreement.eq(1),"non_unanimous":agreement.lt(1),
           "unknown_agreement":agreement.isna(),"short_1_to_10_words":length.le(10),
           "longer_than_10_words":length.gt(10)}
    for name,mask in masks.items():
        y=labels[mask];p=predictions[mask]
        if len(y):
            slices[name]={"n":len(y),"accuracy":float(np.mean(y==p)),
                          "macro_f1":float(f1_score(y,p,labels=LABELS,average="macro",zero_division=0)),
                          "hate_support":int(sum(y==0)),
                          "hate_correct":int(sum((y==0)&(p==0)))}
    result={"data":counts,"fixed_model":"balanced_word_character","folds":folds,
            "mean_macro_f1":float(np.mean([f["macro_f1"] for f in folds])),
            "std_macro_f1":float(np.std([f["macro_f1"] for f in folds],ddof=1)),
            "pooled_report":classification_report(labels,predictions,labels=LABELS,target_names=NAMES,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(labels,predictions,labels=LABELS).tolist(),
            "error_slices":slices,
            "limitation":"Same previously examined source corpus; not independent external validation."}
    output.mkdir(parents=True,exist_ok=True)
    (output/"robustness.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
    ax.bar([str(f["fold"]) for f in folds],[100*f["macro_f1"] for f in folds],color="#21766f")
    ax.axhline(100*result["mean_macro_f1"],color="#172b40",linestyle="--",label="Mean")
    ax.set(title="Cross-fold macro F1 of fixed reference model",xlabel="Evaluation fold",ylabel="Macro F1 (%)",ylim=(0,100))
    ax.legend()
    fig.savefig(output/"cross_fold_robustness.png",dpi=170)
    plt.close(fig)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    print(json.dumps(run(args.data,args.output),indent=2))
