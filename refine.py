"""Compare multiclass decision rules using only training out-of-fold scores."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict

from train import DEFAULT_DATA, ROOT, LABELS, NAMES, load_data, make_models


def decision(probabilities, weights):
    scores = np.asarray(probabilities) * np.asarray(weights)
    return np.asarray(LABELS)[scores.argmax(axis=1)]


def choose_rule(labels, probabilities):
    """Maximise macro F1 over a prespecified grid, breaking ties by hate precision."""
    from sklearn.metrics import precision_score
    trials = []
    for hate in (.4, .6, .8, 1., 1.2, 1.5, 2.):
        for neither in (.7, .85, 1., 1.2, 1.5):
            weights = [hate, 1., neither]
            pred = decision(probabilities, weights)
            trials.append({"weights": weights,
                           "macro_f1": float(f1_score(labels, pred, labels=LABELS,
                                                      average="macro", zero_division=0)),
                           "hate_precision": float(precision_score(labels, pred, labels=LABELS,
                                                             average=None, zero_division=0)[0])})
    return max(trials, key=lambda x: (x["macro_f1"], x["hate_precision"],
                                     -sum(abs(w-1) for w in x["weights"])))


def run(data, output):
    frame, counts = load_data(data)
    train, test = train_test_split(frame, test_size=.25, stratify=frame["label"], random_state=42)
    cv = StratifiedKFold(n_splits=min(3, int(train["label"].value_counts().min())),
                         shuffle=True, random_state=42)
    candidates = {}
    for name, class_weight, c in (("balanced", "balanced", 1.),
                                   ("unweighted", None, 1.),
                                   ("unweighted_c4", None, 4.)):
        model = make_models()["balanced_word_character"]
        model.set_params(model__class_weight=class_weight, model__C=c)
        probs = cross_val_predict(model, train["text"], train["label"], cv=cv,
                                   method="predict_proba")
        rule = choose_rule(train["label"], probs)
        candidates[name] = (model, rule)
    name = max(candidates, key=lambda n: (candidates[n][1]["macro_f1"],
                                         candidates[n][1]["hate_precision"]))
    model, rule = candidates[name]
    model.fit(train["text"], train["label"])
    pred = decision(model.predict_proba(test["text"]), rule["weights"])
    matrix = confusion_matrix(test["label"], pred, labels=LABELS)
    report = {"data": counts, "test_rows": len(test),
              "training_selection": {name: rule for name, (_, rule) in candidates.items()},
              "selected": name, "weights": rule["weights"],
              "test_report": classification_report(test["label"], pred, labels=LABELS,
                    target_names=NAMES, output_dict=True, zero_division=0),
              "confusion_matrix": matrix.tolist(),
              "evaluation": "Exploratory comparison on previously examined test partition"}
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "weights": rule["weights"], "labels": LABELS},
                output / "refined_classifier.joblib")
    (output / "refined_metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
    ConfusionMatrixDisplay(matrix, display_labels=["Hate", "Offensive", "Neither"]).plot(ax=ax, cmap="Blues")
    ax.set_title("Refined decision rule (reused test partition)")
    fig.savefig(output / "refined_confusion_matrix.png", dpi=160)
    plt.close(fig)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output", type=Path, default=ROOT / "results")
    a = p.parse_args()
    print(json.dumps(run(a.data, a.output), indent=2))


if __name__ == "__main__":
    main()
