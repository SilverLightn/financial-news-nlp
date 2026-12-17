# Financial news sentiment and duplicate leakage

Do character n-grams add anything to a word model when near copies of the same headline are removed from the evaluation split? This project uses public finance-related posts from [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) with bearish, bullish and neutral labels. The code was prepared with AI assistance. The evaluation can be reproduced locally.

## Run

```bash
python -m pip install -r requirements.txt
python main.py
python -m unittest -q
```

The script downloads the two CSV splits at the pinned Hugging Face revision in `main.py`. Hashes, overlap counts, and class counts are written to `results/run.json`. The dataset card lists an MIT license. The repository contains code, aggregate evaluation data and a figure. The original posts are fetched separately from the publisher.

## Experiment

I compare a majority baseline with logistic regressions on word features, character features, and both together. The same text normalization masks URLs, cashtags, mentions, and numbers. Vectorizers are fit on training data. The supplied validation split is fixed, and the models use fixed hyperparameters.

For the overlap audit I hash character n-grams and find the closest training example by cosine similarity. I remove exact and near overlaps at a fixed threshold of 0.92 for the deduplicated slice. There are 46 exact overlaps and 56 additional near overlaps. Including duplicate and conflicting validation groups, the full audit reduces 2,388 labeled observations to 2,281. I also look at 147 cleaned examples containing cashtags unseen in training.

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
