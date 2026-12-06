import pandas as pd
from robustness import annotation_agreement


def test_annotation_agreement_uses_minimum_for_duplicates(tmp_path):
    data=pd.DataFrame([{"tweet":"Example","count":3,"hate_speech":0,"offensive_language":3,"neither":0},
        {"tweet":"EXAMPLE","count":3,"hate_speech":0,"offensive_language":2,"neither":1},
        {"tweet":"Invalid","count":3,"hate_speech":0,"offensive_language":1,"neither":0}])
    path=tmp_path/"votes.csv"
    data.to_csv(path,index=False)
    result=annotation_agreement(path)
    assert result["example"]==2/3
    assert "invalid" not in result
