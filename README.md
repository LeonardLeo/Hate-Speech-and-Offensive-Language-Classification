# Hate Speech Detection and Text Classification

Offensive language and hate speech are related categories, but they are not interchangeable. A classifier that treats every offensive post as hate speech risks misrepresenting the text and its intended target. This project examines whether a supervised machine learning model can distinguish three labels in an annotated social-media dataset.

## Dataset and labels

The supplied CSV is located at `Hate Speech Detection Model/twitter.csv`. The text is in the `tweet` column. The target is `class`, with the following original annotation categories:

| Label | Category |
| --- | --- |
| 0 | Hate speech |
| 1 | Offensive language |
| 2 | Neither |

The CSV also contains annotation counts. These are not used as model features because they are directly related to the target and would introduce label leakage. The dataset can contain distressing language. Examples are not reproduced in this documentation.

## Method

Text is case-folded, HTML entities are decoded, and usernames and links are replaced with placeholder tokens. Negation and punctuation are retained. Normalised duplicate messages are removed; all copies of a message with conflicting labels are excluded. The cleaned data is split into 75% training and 25% testing using stratification and a fixed random seed.

The project compares four approaches: a majority-class baseline, a bounded decision tree, class-weighted logistic regression with word features, and class-weighted logistic regression combining word and character features. TF-IDF vocabularies are fitted within each training pipeline, including within cross-validation folds.

The two logistic regression feature configurations are compared using three-fold stratified cross-validation on the training partition. The configuration with the higher mean macro F1 is exported. All four models are evaluated on the test partition for comparison.

Macro F1 assigns the same weight to each class. This matters when a small hate-speech class might otherwise be obscured by strong performance on a much larger offensive-language class.

## Reproduce the analysis

Use Python 3.11 from the repository root, preferably in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python train.py
```

The training command creates:

| File | Contents |
| --- | --- |
| `results/metrics.json` | Data counts, dataset hash, cross-validation scores and held-out classification reports |
| `results/confusion_matrices.png` | Error patterns across all three categories |
| `results/classifier.joblib` | Selected model pipeline |

The original notebook is retained alongside the dataset. It documents the earlier decision-tree approach.

## Interpretation and limitations

The supplied labels reflect annotators' judgements. A prediction is not a factual determination that a person engaged in hate speech. Short posts may lack necessary context, and quoting, irony, reclaimed language or discussion of discrimination can alter meaning. A model trained on this dataset should not be used to make automatic moderation, employment, legal or other consequential decisions. Evaluation on the same source corpus cannot establish fairness across dialects or demographic groups, or reliability on future social-media data.

Data provenance and redistribution permissions should be confirmed before sharing this dataset outside the existing repository.
