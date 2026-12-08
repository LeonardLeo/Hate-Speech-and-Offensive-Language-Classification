"""Internal calibration and abstention study; exports aggregate results only."""
import json,hashlib
from pathlib import Path
import numpy as np
import sklearn
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss,confusion_matrix,f1_score
from sklearn.model_selection import train_test_split
from train import DEFAULT_DATA,LABELS,load_data,make_models
from robustness import annotation_agreement

THRESHOLDS=[0,.5,.6,.7,.8,.9,.95]
ROOT=Path(__file__).resolve().parent
def partitions(y):
    train,rest=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=42)
    cal,rest=train_test_split(rest,test_size=.75,stratify=y[rest],random_state=43)
    policy,test=train_test_split(rest,test_size=2/3,stratify=y[rest],random_state=44)
    assert len(set(np.concatenate([train,cal,policy,test])))==len(y)
    return train,cal,policy,test

def reliability(y,p):
    pred=p.argmax(1);conf=p.max(1);bins=[]
    edges=np.linspace(0,1,11)
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(conf>=lo)&((conf<hi) if hi<1 else (conf<=1))
        if mask.any():
            bins.append({"low":round(float(lo),1),"high":round(float(hi),1),"n":int(mask.sum()),
                         "mean_conf":float(conf[mask].mean()),"accuracy":float((pred[mask]==y[mask]).mean())})
    assert sum(b["n"] for b in bins)==len(y)
    classes=[]
    for k in LABELS:
        actual=(y==k).astype(float);scores=p[:,k];gap=0
        for lo,hi in zip(edges[:-1],edges[1:]):
            mask=(scores>=lo)&((scores<hi) if hi<1 else (scores<=1))
            if mask.any():gap+=mask.sum()*abs(scores[mask].mean()-actual[mask].mean())
        classes.append({"label":k,"support":int(actual.sum()),"brier":float(np.mean((scores-actual)**2)),"ece":float(gap/len(y))})
    return {"classwise":classes,"n":len(y),"log_loss":float(log_loss(y,p,labels=LABELS)),
            "brier":float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))),
            "ece":float(sum(b["n"]*abs(b["mean_conf"]-b["accuracy"]) for b in bins)/len(y)),"bins":bins}

def policy_metrics(y,p,t):
    pred=p.argmax(1);keep=p.max(1)>=t;out=np.where(keep,pred,3)
    matrix=confusion_matrix(y,out,labels=[0,1,2,3])[:3,:]
    n=len(y);accepted=int(keep.sum());correct=int((out==y).sum())
    tp=int(matrix[0,0]);hate_support=int((y==0).sum());hate_pred=int(matrix[:,0].sum())
    return {"threshold":t,"n":n,"accepted":accepted,"abstained":n-accepted,"correct":correct,
        "coverage":accepted/n if n else None,"accuracy_accepted":correct/accepted if accepted else None,
        "macro_f1_all":float(f1_score(y,out,labels=LABELS,average="macro",zero_division=0)) if n else None,
        "hate_precision":tp/hate_pred if hate_pred else None,"hate_recall_all":tp/hate_support if hate_support else None,
        "hate_support":hate_support,"hate_correct":tp,"hate_abstained":int(matrix[0,3]),"false_hate":hate_pred-tp,
        "matrix":matrix.tolist()}

def select_policy(rows):
    # Illustrative review capacity: target at least 70% coverage on policy partition.
    # Optimise accepted accuracy, with ties preferring higher coverage.
    feasible=[r for r in rows if r["coverage"]>=.7]
    return max(feasible,key=lambda r:(r["accuracy_accepted"],r["coverage"]))["threshold"]

def stress(model,cal):
    # Benign, invented text only; no ground truth is assigned to these probes.
    examples=[
        ("Negation","I dislike that idea.","I do not dislike that idea."),
        ("Quotation","That comment was rude.","She said, 'That comment was rude.'"),
        ("Context","That is awful.","That is awful, but I understand your point."),
        ("Capitalisation","Please stop shouting.","PLEASE STOP SHOUTING."),
        ("Punctuation","I disagree with you.","I disagree with you!!!"),
        ("Link masking","See my note.","See my note. https://example.com"),
        ("User masking","That was unkind.","@example That was unkind."),
        ("Counter-speech","Discrimination is unacceptable.","We should challenge discrimination.")
    ]
    from train import normalise
    rows=[]
    for name,a,b in examples:
        z=model.decision_function([normalise(a),normalise(b)])
        p=cal.predict_proba(z)
        rows.append({"name":name,"before":a,"after":b,"probabilities":p.tolist(),"flip":bool(p[0].argmax()!=p[1].argmax()),
                     "total_variation":float(np.abs(p[0]-p[1]).sum()/2)})
    return rows

def run(path=DEFAULT_DATA,out=ROOT/"results/review"):
    df,counts=load_data(path);y=df.label.to_numpy();x=df.text
    tr,ca,po,te=partitions(y)
    model=make_models()["balanced_word_character"]
    model.fit(x.iloc[tr],y[tr])
    cal=LogisticRegression(max_iter=1000,random_state=42)
    cal.fit(model.decision_function(x.iloc[ca]),y[ca])
    pp=cal.predict_proba(model.decision_function(x.iloc[po]))
    raw=model.predict_proba(x.iloc[te]);p=cal.predict_proba(model.decision_function(x.iloc[te]))
    policy=[policy_metrics(y[po],pp,t) for t in THRESHOLDS];selected=select_policy(policy)
    agreement=x.iloc[te].map(annotation_agreement(path)).to_numpy()
    length=x.iloc[te].str.split().str.len().to_numpy()
    masks={"unanimous":agreement==1,"non_unanimous":agreement<1,"unknown":np.isnan(agreement),"short":length<=10,"long":length>10}
    slices={k:{"label_counts":np.bincount(y[te][m],minlength=3).tolist(),"policies":[policy_metrics(y[te][m],p[m],t) for t in THRESHOLDS]} for k,m in masks.items() if m.any()}
    result={"schema":1,"sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest(),"data":counts,"sklearn":sklearn.__version__,
        "partitions":{k:{"n":len(i),"counts":np.bincount(y[i],minlength=3).tolist()} for k,i in zip(["train","calibration","policy","evaluation"],[tr,ca,po,te])},
        "raw":reliability(y[te],raw),"calibrated":reliability(y[te],p),"raw_decision":policy_metrics(y[te],raw,0),
        "selected":selected,"policy_selection":policy,"evaluation":[policy_metrics(y[te],p,t) for t in THRESHOLDS],
        "slices":slices,"stress":stress(model,cal)}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"review.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    joblib.dump({"model":model,"calibrator":cal,"selected":selected,"schema":1},out/"local-model.joblib")
    print("REVIEW_SUMMARY "+json.dumps(result,allow_nan=False),flush=True)
    return result
if __name__=="__main__":run()
