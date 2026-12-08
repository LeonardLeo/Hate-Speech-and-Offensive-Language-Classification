# Reference classification experiments

Offensive language and hate speech are related categories, but they are not interchangeable. A classifier that treats every offensive post as hate speech risks misrepresenting the text and its intended target. This project examines whether a supervised machine learning model can distinguish three labels in an annotated social-media dataset.

## Dataset and labels

The supplied CSV is located at `Hate Speech Detection Model/twitter.csv`. The text is in the `tweet` column. The target is `class`, with the following original annotation categories:

| Label | Category |
| --- | --- |
| 0 | Hate speech |
| 1 | Offensive language |
| 2 | Neither |

The CSV also contains annotation counts. These are not used as model features because they are directly related to the target and would introduce label leakage. The dataset can contain distressing language. Examples are not reproduced in this documentation.

## Data provenance

Davidson, T., Warmsley, D., Macy, M. and Weber, I. (2017). *Automated Hate Speech Detection and the Problem of Offensive Language*. ICWSM, 512–515. [Authors' repository](https://github.com/t-davidson/hate-speech-and-offensive-language); [published dataset checksum](https://huggingface.co/datasets/tdavidson/hate_speech_offensive/blob/46ff5f98edd1b55581dddad5b6727f7b0103b/dataset_infos.json). Local SHA-256 `fcb8bc7c68120ae4af04a5b9acd58585513ede11e1548ebf36a5c2040b6f6281` matches the published `labeled_data.csv` checksum exactly. The upstream [MIT licence](https://github.com/t-davidson/hate-speech-and-offensive-language/blob/master/LICENSE) identifies Tom Davidson (2017) as copyright holder. Underlying third-party tweet rights are a separate question.

## Method

Text is case-folded, HTML entities are decoded, and usernames and links are replaced with placeholder tokens. Negation and punctuation are retained. Normalised duplicate messages are removed; all copies of a message with conflicting labels are excluded. The cleaned data is split into 75% training and 25% testing using stratification and a fixed random seed.

The project compares four approaches: a majority-class baseline, a bounded decision tree, class-weighted logistic regression with word features, and class-weighted logistic regression combining word and character features. TF-IDF vocabularies are fitted within each training pipeline, including within cross-validation folds.

The two logistic regression feature configurations are compared using three-fold stratified cross-validation on the training partition. The configuration with the higher mean macro F1 is exported. All four models are evaluated on the test partition for comparison.

Macro F1 assigns the same weight to each class. This matters when a small hate-speech class might otherwise be obscured by strong performance on a much larger offensive-language class.

## Reproduce the analysis

Use Python 3.11 from the repository root, preferably in a virtual environment.

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
python -m pytest -q
python train.py
```

The training command creates:

| File | Contents |
| --- | --- |
| `results/metrics.json` | Data counts, dataset hash, cross-validation scores and held-out classification reports |
| `results/confusion_matrices.png` | Error patterns across all three categories |
| `results/classifier.joblib` | Selected model pipeline |

The notebook alongside the dataset covers the decision-tree approach.

## Results

Of the 24,783 supplied posts, 56 rows were removed because their normalised text had conflicting labels and 216 duplicate rows were removed. The remaining 24,511 posts comprised 1,412 hate-speech examples, 18,993 offensive-language examples and 4,106 neither examples. The test partition contained 6,128 posts.

| Model | Accuracy | Macro F1 | Hate-speech recall |
| --- | ---: | ---: | ---: |
| Majority baseline | 77.48% | 29.10% | 0.00% |
| Decision tree | 89.03% | 69.31% | 23.51% |
| Balanced word features | 87.78% | 74.06% | 54.39% |
| Balanced word and character features | 88.17% | 74.59% | 54.67% |

The combined feature configuration was selected on the training data, where mean cross-validation macro F1 was 73.29%, compared with 72.71% for word features alone.

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Hate speech | 38.07% | 54.67% | 44.88% |
| Offensive language | 96.45% | 89.30% | 92.74% |
| Neither | 79.18% | 94.45% | 86.15% |

[Recall by class on the held-out partition](class-recall.svg)

The decision tree has higher overall accuracy, but it identifies only 83 of the 353 hate-speech posts. The selected classifier identifies 193, while misclassifying 290 offensive-language posts and 24 neither posts as hate speech. Its low hate-speech precision is an important limitation for moderation applications.

The [full validation run](https://github.com/LeonardLeo/Hate-Speech-and-Offensive-Language-Classification/actions/runs/47664242769) contains the recorded metrics, confusion matrices and four passing tests.

## Follow-up decision-rule experiment

Run `python refine.py` to compare three logistic regression configurations and class-specific score multipliers. The multipliers are chosen from a fixed grid using macro F1 on out-of-fold training predictions, not test labels. The original test partition is reused, so results are exploratory rather than independent validation. The logistic regression model bundle stores the classifier and its decision rule separately from the reference model.

### Follow-up results

The training-only selection chose class-weighted logistic regression with decision multipliers of 0.6, 1.0 and 0.7 for hate speech, offensive language and neither respectively. Its out-of-fold macro F1 was 73.81%.

| Metric | Reference classifier | Refined decision rule |
| --- | ---: | ---: |
| Accuracy | 88.17% | 89.65% |
| Macro F1 | 74.59% | 75.88% |
| Hate-speech precision | 38.07% | 44.87% |
| Hate-speech recall | 54.67% | 49.58% |
| Hate-speech F1 | 44.88% | 47.11% |
| False hate-speech classifications | 314 | 215 |

The refined rule reduces incorrect hate-speech labels from 314 to 215, at the cost of detecting 18 fewer of the 353 annotated hate-speech posts. The remaining error rates are substantial. Neither classifier is suitable for autonomous moderation. The [refinement validation](https://github.com/LeonardLeo/Hate-Speech-and-Offensive-Language-Classification/actions/runs/47682231057) passed six automated tests. The comparison reuses a previously examined test partition and is not independent validation.

## Robustness and disagreement analysis

Run `python robustness.py` to evaluate the fixed reference word-and-character logistic regression model across five stratified folds. Each post receives exactly one out-of-fold prediction. Macro F1 is reported by fold, alongside pooled class metrics and error slices by annotation agreement and post length. The annotation counts are used only for error analysis, never as model inputs.

This is an additional internal robustness check on the previously examined source corpus, not a new external test. The group-level annotation agreement is conservatively defined as the minimum agreement among normalised duplicates. Agreement is measured from the original annotator votes, not assumed from the class label. Results for the non-unanimous slice reflect ambiguity in the annotation process as well as model errors.

### Measured cross-fold results

The five-fold evaluation covered all 24,511 cleaned posts. Mean macro F1 was 74.29%, with a sample standard deviation of 0.42 percentage points. Fold scores were 74.12%, 74.38%, 73.91%, 74.98% and 74.08%. Pooled accuracy was 87.86%.

| Annotation or text slice | Posts | Accuracy | Macro F1 | Hate-speech recall |
| --- | ---: | ---: | ---: | ---: |
| Unanimous votes | 17,273 | 94.47% | 76.69% | 75.19% |
| Non-unanimous votes | 7,238 | 72.11% | 65.89% | 51.13% |
| 1–10 words | 9,200 | 88.60% | 75.91% | 64.66% |
| More than 10 words | 15,311 | 87.42% | 73.26% | 50.11% |

[Accuracy and macro F1 across annotation-agreement slices](annotation-agreement.svg)

Accuracy is 22.36 percentage points lower for non-unanimous annotations. Moreover, 1,150 of the 1,412 hate-speech examples fall in this disagreement group. This is an association, not proof that disagreement causes model errors; the class distributions also differ across the slices.

The [recorded robustness run](https://github.com/LeonardLeo/Hate-Speech-and-Offensive-Language-Classification/actions/runs/47697875473) passed seven automated tests and produced the complete pooled classification report, fold metrics, confusion matrix and error-slice summaries. Despite stable aggregate macro F1, the pooled hate-speech F1 is only 44.65%, reinforcing the limitations of this task.

## Interpretation and limitations

The supplied labels reflect annotators' judgements. A prediction is not a factual determination that a person engaged in hate speech. Short posts may lack necessary context, and quoting, irony, reclaimed language or discussion of discrimination can alter meaning. A model trained on this dataset should not be used to make automatic moderation, employment, legal or other consequential decisions. Evaluation on the same source corpus cannot establish fairness across dialects or demographic groups, or reliability on future social-media data.

The source checksum has been verified; underlying tweet rights require separate consideration.
