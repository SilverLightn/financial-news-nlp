# Financial sentiment after removing split overlap

Near-duplicate financial posts make it easy to overstate how well a classifier generalizes. The audit found **46 exact** and **56 additional near** overlaps across the supplied splits. On the cleaned validation set, adding character n-grams lifted macro-F1 from **0.765 to 0.780**.

The [Twitter Financial News Sentiment dataset](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) labels finance-related posts as bearish, bullish, or neutral. Code and write-up prepared with AI assistance.

## Run

```bash
python -m pip install -r requirements.txt
python main.py
python -m unittest -q
```

The script downloads the two CSV splits at the pinned Hugging Face revision in `main.py`. Hashes, overlap counts, and class counts are written to `results/run.json`. The dataset card lists an MIT license. The repository contains code, aggregate evaluation data and a figure. The original posts are fetched separately from the publisher.

## Experiment

The benchmark compares the majority class with three logistic regressions: words, characters, and words plus characters. The same text normalization masks URLs, cashtags, mentions, and numbers. Vectorizers are fit on training data. The supplied validation split is fixed, and the models use fixed hyperparameters.

The audit hashes character n-grams and finds the closest training example by cosine similarity. The cleaned slice excludes exact matches and pairs with similarity of at least 0.92. There are 46 exact overlaps and 56 additional near overlaps. Including duplicate and conflicting validation groups, the full audit reduces 2,388 labeled observations to 2,281. A separate slice contains 147 cleaned examples with cashtags absent from training.

## Macro-F1

| Model | Official validation | Deduplicated | Unseen cashtags |
|---|---:|---:|---:|
| Majority baseline | .264 | .264 | .246 |
| Word TF-IDF | .774 | .765 | .819 |
| Character TF-IDF | .773 | .766 | .798 |
| Word + character TF-IDF | .789 | .780 | .852 |

The combined model improves macro-F1 by 0.0153 over word-only on the cleaned slice. A paired row bootstrap gives a 95% interval of roughly 0.001 to 0.029 for the difference. It treats observations as independent, so this interval is descriptive if related stories remain grouped. The unseen-cashtag slice is small and should be read alongside class counts and the confusion matrix.

![Normalized confusion matrix](results/confusion_matrix.png)

The dataset provides judgment labels and established train/validation splits. It has no publication-time field or realized price targets. This experiment evaluates sentiment classification. A price-prediction study would need timestamped news, alignment to the next executable session, and a comparison with price-only signals after costs.

## Can confidence support abstention?

The December 2026 extension tests temperature scaling and confidence-based abstention. The clean training pool is split 80/20 using a fixed stratified seed. Near-duplicate overlaps between the fit and calibration subsets are excluded from calibration. The combined word/character model fits 7,534 training rows; temperature and confidence thresholds are fitted using only the 1,848 remaining calibration rows. The original deduplicated validation split (2,281 rows) stays untouched for this fit. Scores below refer to a smaller fitted model, not the full-training classifier above.

```bash
python calibration.py
python -m unittest -q
```

| Confidence model | Validation accuracy | Log loss | Multiclass Brier | Top-label ECE (10 bins) |
|---|---:|---:|---:|---:|
| Raw | .8378 | .4318 | .2361 | .0101 |
| Temperature-scaled (T=1.097) | .8378 | .4341 | .2370 | .0215 |

Calibration did not generalize better on this split. The fitted temperature increased log loss and ECE; no improvement claim is made. Confidence thresholds selected on the training-only calibration set nonetheless illustrate selective classification:

| Target calibration coverage | Actual validation coverage, raw | Accuracy accepted, raw |
|---|---:|---:|
| 100% | 100.0% | 83.8% |
| 90% | 89.9% | 88.1% |
| 75% | 74.2% | 92.4% |
| 50% | 48.8% | 96.1% |

The accepted subset is not a random sample, so the accuracy increase is a coverage trade-off, not an increase in overall classification quality. Full metrics cover the official, cleaned and unseen-cashtag slices: [calibration](results/calibration/metrics.csv), [coverage/accuracy](results/calibration/selectivity.csv), [data hashes and split audit](results/calibration/run.json). The dataset lacks publication timestamps and price outcomes; confidence is about label prediction, not market return.

## Do compact pretrained embeddings add value?

A frozen, general-purpose [MiniLM-L6-v2 sentence transformer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) supplies 384-dimensional embeddings via a pinned quantized ONNX artifact (23.0 MB). The model runs on an AVX2 CPU with no gradient updates. Inputs use the same normalized text as TF-IDF, with 128-token truncation, attention-mask mean pooling and L2 normalization. A logistic regression with fixed C=4 compares sparse word/character features, dense embeddings alone, and their concatenation. Only the deduplicated training rows (9,418) are used to fit the classifiers; the supplied validation split is evaluated using the original leakage audit. The general-purpose pretraining corpus was not independently audited for overlap with sentiment data.

```bash
python -m pip install -r requirements-transformer.txt
python transformer_benchmark.py --threads 4
python -m unittest -q
```

| Features | Clean macro-F1 (n=2,281) | Clean log loss | Unseen-cashtag F1 (n=147) |
|---|---:|---:|---:|
| Word + char | .7804 | .4173 | .8515 |
| Frozen MiniLM | .6971 | .5321 | .7003 |
| Sparse + dense | .7905 | .4016 | .8316 |

The hybrid gives a modest point improvement on the cleaned slice (+0.0101 macro-F1), but a paired row bootstrap CI of approximately −.0067 to +.0265 includes zero and may be too narrow if related stories remain grouped. In particular, generalization to unseen cashtags did not improve. The compact neural model alone is weaker than TF-IDF; a larger model or fine-tuning is not automatically preferable. See [metrics](results/transformer/metrics.csv) and [pinned model/data hashes and parameters](results/transformer/run.json). The original text and model weights are fetched from the publishers and are not committed.
