import pandas as pd
import pytest

from train import load_data, normalise, run


def test_normalise_retains_negation_and_masks_identifiers():
    assert normalise("RT @example: I do NOT agree! https://example.org/") == "i do not agree! urltoken"
    assert normalise("A &amp; B") == "a & b"


def fixture_csv(tmp_path):
    rows = [{"tweet": f"{term} example {i}", "class": label}
            for label, term in enumerate(("category alpha", "category beta", "category gamma"))
            for i in range(24)]
    rows += [rows[0].copy(), {"tweet": rows[1]["tweet"].upper(), "class": 1},
             {"tweet": "", "class": 2}]
    path = tmp_path / "posts.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_cleaning(tmp_path):
    frame, stats = load_data(fixture_csv(tmp_path))
    assert len(frame) == 71
    assert stats["invalid_rows"] == 1
    assert stats["duplicate_rows"] == 1
    assert stats["conflicting_rows"] == 2
    assert frame["text"].is_unique


def test_missing_schema(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"other": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        load_data(path)


def test_full_pipeline(tmp_path):
    out = tmp_path / "results"
    result = run(fixture_csv(tmp_path), out)
    assert result["chosen_model"] in result["training_cv"]
    for model in result["models"].values():
        assert sum(map(sum, model["confusion_matrix"])) == result["split"]["test"]
    assert (out / "classifier.joblib").stat().st_size > 0
    assert (out / "confusion_matrices.png").stat().st_size > 0
