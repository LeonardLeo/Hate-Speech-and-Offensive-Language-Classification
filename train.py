"""Multiclass text classification on annotated social-media posts."""
import argparse
import hashlib
import html
import json
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "Hate Speech Detection Model/twitter.csv"
LABELS = [0, 1, 2]
NAMES = ["hate_speech", "offensive", "neither"]


def normalise(value):
    """Mask identifiers and links, retaining punctuation, negation and words."""
    value = html.unescape(value).casefold()
    value = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", value)
    value = re.sub(r"(?<!\w)@\w+", " USERTOKEN ", value)
    value = re.sub(r"^\s*rt\s+usertoken\s*:?", " ", value, flags=re.IGNORECASE)
    return " ".join(value.split()).casefold()


def load_data(path):
    raw = pd.read_csv(path)
    missing = {"tweet", "class"} - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = raw[["tweet", "class"]].rename(columns={"tweet": "text", "class": "label"}).copy()
    df = df.dropna(subset=["text", "label"])
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin(LABELS)].copy()
    df["text"] = df["text"].astype(str).map(normalise)
    df = df[df["text"].ne("")]
    valid = len(df)
    conflict = df.groupby("text")["label"].transform("nunique").gt(1)
    conflicting = int(conflict.sum())
    df = df.loc[~conflict].drop_duplicates("text").sort_values("text").reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    if set(df["label"]) != set(LABELS) or df["label"].value_counts().min() < 5:
        raise ValueError("At least five examples per class are required.")
    return df, {"source_rows": len(raw), "invalid_rows": len(raw)-valid,
                "conflicting_rows": conflicting, "duplicate_rows": valid-conflicting-len(df),
                "usable_rows": len(df), "class_counts": {
                    str(k): int(v) for k, v in df["label"].value_counts().items()}}


def make_models():
    def words():
        return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=50000)
    def combined():
        return FeatureUnion([
            ("words", words()),
            ("characters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                          sublinear_tf=True, max_features=50000)),
        ])
    return {
        "majority": Pipeline([("features", words()), ("model", DummyClassifier(strategy="most_frequent"))]),
        "decision_tree": Pipeline([("features", words()), ("model", DecisionTreeClassifier(
            max_depth=40, min_samples_leaf=3, random_state=42))]),
        "balanced_word": Pipeline([("features", words()), ("model", LogisticRegression(
            class_weight="balanced", max_iter=1500, random_state=42))]),
        "balanced_word_character": Pipeline([("features", combined()), ("model", LogisticRegression(
            class_weight="balanced", max_iter=1500, random_state=42))]),
    }


def run(path, output):
    df, counts = load_data(path)
    train, test = train_test_split(df, test_size=.25, stratify=df["label"], random_state=42)
    assert set(train["text"]).isdisjoint(test["text"])
    models = make_models()
    folds = min(3, int(train["label"].value_counts().min()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = {}
    for name in ("balanced_word", "balanced_word_character"):
        values = cross_val_score(models[name], train["text"], train["label"], scoring="f1_macro", cv=cv)
        scores[name] = {"fold_scores": values.tolist(), "mean_macro_f1": float(values.mean())}
    chosen = max(scores, key=lambda n: scores[n]["mean_macro_f1"])
    output.mkdir(parents=True, exist_ok=True)
    results = {"dataset_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
               "sklearn_version": sklearn.__version__, "data": counts,
               "split": {"train": len(train), "test": len(test)},
               "training_cv": scores, "chosen_model": chosen, "models": {}}
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    for (name, model), ax in zip(models.items(), axes.flat):
        model.fit(train["text"], train["label"])
        pred = model.predict(test["text"])
        matrix = confusion_matrix(test["label"], pred, labels=LABELS)
        results["models"][name] = {
            "classification_report": classification_report(test["label"], pred, labels=LABELS,
                target_names=NAMES, output_dict=True, zero_division=0),
            "confusion_matrix": matrix.tolist(),
        }
        ConfusionMatrixDisplay(matrix, display_labels=["Hate", "Offensive", "Neither"]).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(name.replace("_", " ").title())
        if name == chosen:
            joblib.dump(model, output / "classifier.joblib")
    fig.savefig(output / "confusion_matrices.png", dpi=150)
    plt.close(fig)
    (output / "metrics.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output), indent=2))


if __name__ == "__main__":
    main()
