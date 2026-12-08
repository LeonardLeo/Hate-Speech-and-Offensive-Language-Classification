# Hate Speech and Offensive Language Classification

The model can achieve more than 97% accuracy on the predictions it accepts while correctly labelling only three of 283 annotated hate-speech posts. That result came from rejecting low-confidence predictions on a held-out partition of the Davidson et al. corpus. It illustrates how an apparently strong aggregate measure can conceal a failure on the class that matters most.

Margin is a research workbench for examining those errors, comparing probability estimates before and after calibration, and exploring how changes in text affect a classifier.

![Decision review with coverage, class-specific recall and abstentions](docs/screenshots/policy-desktop.jpg)

## Explore the workbench

Download or clone the repository and open `workbench/index.html` in a browser. The recorded aggregate analysis is included, so the Decision review, Calibration and Language probes workspaces do not need a Python server or internet connection.

For local inference, install the dependencies, train the model and start the local server with Python 3.11:

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
python review_experiment.py
python review_server.py
```

Open http://127.0.0.1:8765 and select Text inspection. The server loads the locally generated model, accepts text only from the loopback origin and does not log or persist submitted text. Do not load model artifacts from untrusted sources.

[Mobile decision review](docs/screenshots/policy-mobile.jpg) | [Annotation disagreement](docs/screenshots/disagreement-desktop.jpg)

## Corpus and experimental design

The supplied dataset contains 24,783 social-media posts with three annotation labels: hate speech, offensive language and neither. I case-fold the text, decode HTML entities, mask user mentions and links, preserve negation and punctuation, remove normalised duplicates and exclude conflicting duplicate labels. This leaves 24,511 posts.

The corpus contains distressing language. Source posts are not displayed by the workbench, and annotation counts are never used as model inputs.

| Partition | Posts | Hate speech | Offensive | Neither |
| --- | ---: | ---: | ---: | ---: |
| train | 14,706 | 847 | 11395 | 2464 |
| calibration | 2,451 | 141 | 1899 | 411 |
| policy | 2,451 | 141 | 1900 | 410 |
| evaluation | 4,903 | 283 | 3799 | 821 |

A fixed class-weighted logistic regression pipeline combines word and character TF-IDF features. The vocabulary and classifier are fitted on the training partition. A separate multinomial logistic regression calibrator is fitted to the raw model logits using the calibration partition. The policy partition selects a threshold and the evaluation partition is used for the reported metrics.

These four partitions are disjoint within this experiment. The corpus has been examined in earlier experiments, so the evaluation is internal, not a fresh external benchmark. Near-duplicates beyond the normalisation rule are not grouped.

## Calibration and class-level performance

![Reliability diagram and class-specific calibration measures](docs/screenshots/calibration-desktop.jpg)

| Probability measure | Raw | Calibrated |
| --- | ---: | ---: |
| Log loss | 0.367 | 0.274 |
| Multiclass Brier score | 0.195 | 0.147 |
| Top-label expected calibration error | 4.2% | 1.2% |

Log loss and Brier score assess probability quality. The reliability diagram uses ten equal-width confidence bins and records their support. Top-label ECE is a weighted absolute difference between observed accuracy and mean confidence within each bin. The class-specific view applies the same calculation to each class probability against its binary label.

| Class | Raw Brier | Calibrated Brier | Raw ECE | Calibrated ECE |
| --- | ---: | ---: | ---: | ---: |
| Hate speech | 0.061 | 0.044 | 7.9% | 0.6% |
| Offensive language | 0.096 | 0.068 | 11.5% | 1.8% |
| Neither | 0.038 | 0.035 | 4.3% | 1.0% |

Despite better probability scores, calibrated argmax decisions identify 64 of 283 hate-speech labels, compared with 151 for raw argmax decisions. Calibration changes the decision boundary as well as the probability estimates. The raw model's macro F1 is 73.4%, compared with 70.6% after calibration. A small calibration error does not guarantee good minority-class recall.

## Abstention and the choice of objective

The illustrative policy maximises accuracy among accepted predictions subject to at least 70% coverage on the policy partition. It selects a 90.0% threshold, with 71.1% policy coverage. This objective intentionally does not target minority-class recall and is not a recommended moderation policy.

| Minimum probability | Coverage | Accepted accuracy | Hate recall (all) | False hate labels |
| --- | ---: | ---: | ---: | ---: |
| 0.0% | 100.0% | 90.1% | 22.6% | 49 |
| 50.0% | 98.6% | 90.7% | 20.1% | 47 |
| 60.0% | 94.0% | 92.6% | 14.5% | 22 |
| 70.0% | 89.2% | 94.3% | 9.9% | 10 |
| 80.0% | 82.0% | 96.1% | 5.3% | 5 |
| 90.0% | 70.5% | 97.4% | 1.1% | 2 |
| 95.0% | 54.8% | 98.4% | 0.4% | 0 |

At the selected threshold, 1,447 of 4,903 evaluation posts are unresolved. Among the 283 annotated hate-speech posts, 3 receive the correct label, 214 are abstained and 66 receive an incorrect accepted label. Abstention is not treated as correctness. The interface reports coverage, accepted accuracy, hate precision, all-post hate recall and the full three-by-four decision matrix.

At the same threshold, coverage is 79.2% for unanimous annotations and 49.9% for non-unanimous annotations. The latter contains 231 of the 283 annotated hate-speech posts. Differences in class composition complicate comparisons. Annotation agreement is the minimum among normalised duplicates and is used only for retrospective analysis.

## Controlled language probes and local inspection

![Controlled quotation probe with probability comparisons](docs/screenshots/probes-desktop.jpg)

Eight invented, non-abusive text pairs examine negation, quotation, added context, capitalisation, punctuation, link and user masking, and counter-speech. They are sensitivity probes, not a labelled accuracy test. The probability shift is total variation distance: half the sum of the absolute changes in the three probabilities.

Capitalisation produces no shift because of case-folding. Adding a link to one benign sentence changes the estimated distribution by 35.6% and changes the top label. Replacing the link with a placeholder does not remove its influence.

![Local inference with editable inspection threshold and aggregate feature contributions](docs/screenshots/inspection-desktop.jpg)

Text inspection shows estimated annotation probabilities and lets the reader choose an illustrative threshold. No matched features triggers abstention regardless of the threshold. The contribution table decomposes the difference between the raw top and runner-up class logits into word and character feature groups plus the intercept difference. The groups sum to the raw logit margin, not the calibrated probability difference. They are not causal explanations or determinations of intent.

## Reproduce the results

```bash
python -m pytest -q
python review_experiment.py
```

The script writes `results/review/review.json` and a local model artifact. The [recorded report](workbench/review-data.js) contains aggregate metrics, partition counts, decision matrices and invented probes from the [recording workflow](https://github.com/LeonardLeo/Hate-Speech-and-Offensive-Language-Classification/actions/runs/47970653827). It does not contain original posts or model weights. Small numerical differences were observed across runners even with pinned dependencies and fixed splits; the recorded snapshot is retained, and regression checks compare fresh results using explicit tolerances rather than assuming identical floating-point optimisation.

The original training, decision-rule refinement and five-fold robustness experiments remain reproducible through `train.py`, `refine.py` and `robustness.py`. Their findings are in [the reference experiments](docs/reference-experiments.md). They use different splits and cannot be directly compared as if they were identical held-out populations.

## Source and limitations

Davidson, T., Warmsley, D., Macy, M. and Weber, I. (2017). *Automated Hate Speech Detection and the Problem of Offensive Language*. ICWSM, 512–515. [Authors' repository](https://github.com/t-davidson/hate-speech-and-offensive-language) and [dataset checksum](https://huggingface.co/datasets/tdavidson/hate_speech_offensive/blob/46ff5f98edd1b55581dddad5b6727f7b0103b/dataset_infos.json). Source SHA-256: `fcb8bc7c68120ae4af04a5b9acd58585513ede11e1548ebf36a5c2040b6f6281`. The upstream repository is MIT-licensed; underlying third-party tweet rights remain a separate consideration.

The labels describe annotator judgements, not facts about a person's behaviour or intent. The model lacks wider conversation context, and the experiments do not establish fairness across dialects or demographic groups, performance on future data, or external validity. The classifier should not be used for automatic moderation, employment, legal or other consequential decisions. The local application is a research tool, not a production service.
