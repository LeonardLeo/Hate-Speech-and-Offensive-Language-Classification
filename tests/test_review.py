import numpy as np
from review_experiment import partitions,reliability,policy_metrics,select_policy
from review_server import predict
from train import make_models
from sklearn.linear_model import LogisticRegression

def test_partitions():
    y=np.repeat([0,1,2],100)
    parts=partitions(y)
    assert [len(p) for p in parts]==[180,30,30,60]
    assert len(set(np.concatenate(parts)))==300
def test_abstention():
    y=np.array([0,0,1,2]);p=np.array([[.8,.1,.1],[.4,.5,.1],[.1,.8,.1],[.1,.2,.7]])
    r=policy_metrics(y,p,.75)
    assert r["accepted"]==2 and r["hate_recall_all"]==.5 and r["hate_abstained"]==1
    assert sum(map(sum,r["matrix"]))==4
    assert policy_metrics(y,p,.95)["accuracy_accepted"] is None
def test_reliability():
    y=np.array([0,1,2]);p=np.eye(3)
    r=reliability(y,p)
    assert r["ece"]==0 and r["brier"]==0 and sum(b["n"] for b in r["bins"])==3
def test_policy_selection():
    rows=[{"threshold":0,"coverage":1,"accuracy_accepted":.7},{"threshold":.8,"coverage":.6,"accuracy_accepted":.99},{"threshold":.6,"coverage":.75,"accuracy_accepted":.85}]
    assert select_policy(rows)==.6
def test_raw_contribution_sum():
    x=["rude comment","unkind remark","please stop","bad idea","good morning","nice day"]*4
    y=np.array([0,0,1,1,2,2]*4)
    m=make_models()["balanced_word_character"];m.fit(x,y)
    c=LogisticRegression().fit(m.decision_function(x),y)
    r=predict({"model":m,"calibrator":c},"good morning")
    total=r["intercept_difference"]+sum(g["positive"]+g["negative"] for g in r["contributions"])
    assert np.isclose(total,r["raw_margin"])
    assert np.isclose(sum(r["probabilities"]),1)

def test_calibration_bins_and_classes():
    y=np.array([0,1,2,0]);p=np.array([[.7,.2,.1],[.1,.6,.3],[.2,.2,.6],[.9,.05,.05]])
    r=reliability(y,p)
    assert sum(b["n"] for b in r["bins"])==4
    assert sum(c["support"] for c in r["classwise"])==4
    assert np.isclose(sum(c["brier"] for c in r["classwise"]),r["brier"])
