import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import FeatureUnion, make_pipeline
from threadpoolctl import threadpool_limits


DATASET = "zeroshot/twitter-financial-news-sentiment"
REVISION = "ccbe24de388e287beb92dd393a335c376b350ac3"
LABELS = (0, 1, 2)
LABEL_NAMES = ("bearish", "bullish", "neutral")
TICKER = re.compile(r"\$([A-Za-z][A-Za-z0-9._-]{0,11})")
URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION = re.compile(r"(?<!\w)@[\w_]+")


def normalize(text):
    text = URL.sub(" url ", text)
    text = MENTION.sub(" user ", text)
    text = TICKER.sub(" ticker ", text)
    text = re.sub(r"\d+(?:[.,]\d+)?", " num ", text)
    return " ".join(text.casefold().split())


def load_split(data_dir, filename):
    path = data_dir / filename
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with urlopen(f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{filename}",
                     timeout=60) as response:
            path.write_bytes(response.read())
    frame = pd.read_csv(path, dtype={"text": str, "label": int}).dropna(subset=["text"])
    if set(frame["label"]) != set(LABELS):
        raise ValueError(f"Unexpected labels in {filename}")
    frame["normalized"] = frame["text"].map(normalize)
    frame["tickers"] = frame["text"].map(lambda text: frozenset(x.upper() for x in TICKER.findall(text)))
    return frame, hashlib.sha256(path.read_bytes()).hexdigest()


def unique_consistent(frame):
    consistent = frame.groupby("normalized")["label"].transform("nunique").eq(1)
    return frame.loc[consistent & frame["normalized"].ne("")].drop_duplicates("normalized")


def leakage_audit(train, validation):
    cleaned = unique_consistent(train)
    exact = validation["normalized"].isin(train["normalized"])
    # The similarity model is stateless and labels are never used to detect
    # overlap between train and validation.
    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 5), alternate_sign=False,
                                   n_features=2**18, norm="l2", binary=True)
    reference = vectorizer.transform(train["normalized"])
    queries = vectorizer.transform(validation["normalized"])
    neighbors = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute", n_jobs=1)
    neighbors.fit(reference)
    similarity = np.concatenate([
        1 - neighbors.kneighbors(queries[i:i + 256], return_distance=True)[0].ravel()
        for i in range(0, queries.shape[0], 256)
    ])
    near = similarity >= 0.92
    unique = validation.index.isin(unique_consistent(validation).index)
    clean = ~exact.to_numpy() & ~near & unique
    training_tickers = set().union(*train["tickers"])
    unseen = np.array([bool(tickers and tickers.isdisjoint(training_tickers))
                       for tickers in validation["tickers"]])
    slices = {
        "official_validation": np.ones(len(validation), dtype=bool),
        "deduplicated": clean,
        "unseen_cashtags": clean & unseen,
    }
    diagnostics = {
        "original_train": len(train),
        "unique_consistent_train": len(cleaned),
        "official_validation": len(validation),
        "exact_overlap": int(exact.sum()),
        "additional_near_overlap": int((near & ~exact.to_numpy()).sum()),
        "deduplicated_validation": int(clean.sum()),
        "unseen_cashtags": int((clean & unseen).sum()),
    }
    return cleaned, slices, diagnostics


def word_features():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b")


def char_features():
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                           max_features=45_000, sublinear_tf=True)


def train_models(train):
    def classifier(features):
        return make_pipeline(features, LogisticRegression(max_iter=400, C=4.0, random_state=42))

    models = {
        "majority": DummyClassifier(strategy="prior"),
        "word_tfidf": classifier(word_features()),
        "char_tfidf": classifier(char_features()),
        "word_and_char": classifier(FeatureUnion([("word", word_features()), ("char", char_features())])),
    }
    for model in models.values():
        model.fit(train["normalized"], train["label"])
    return models


def scores(y, probabilities):
    predicted = probabilities.argmax(axis=1)
    return {
        "n": len(y),
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro", labels=LABELS, zero_division=0),
        "log_loss": log_loss(y, probabilities, labels=LABELS),
    }


def bootstrap_difference(y, word, combined, repetitions=1000):
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(repetitions):
        indices = rng.integers(len(y), size=len(y))
        baseline = f1_score(y[indices], word[indices], average="macro", labels=LABELS,
                            zero_division=0)
        candidate = f1_score(y[indices], combined[indices], average="macro", labels=LABELS,
                             zero_division=0)
        differences.append(candidate - baseline)
    return np.quantile(differences, [0.025, 0.975]).tolist()


def plot_confusion(y, predictions, path):
    matrix = confusion_matrix(y, predictions, labels=LABELS, normalize="true")
    fig, axis = plt.subplots(figsize=(6, 4))
    image = axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    for row in range(len(LABELS)):
        for col in range(len(LABELS)):
            value = matrix[row, col]
            axis.text(col, row, f"{value:.0%}", ha="center", va="center",
                      color="white" if value > 0.55 else "black")
    axis.set_xticks(range(len(LABELS)), LABEL_NAMES)
    axis.set_yticks(range(len(LABELS)), LABEL_NAMES)
    axis.set(title="Word + character model on deduplicated validation", xlabel="Predicted",
             ylabel="Label")
    fig.colorbar(image, ax=axis, label="Share of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Benchmark financial sentiment models")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train, train_sha = load_split(args.data, "sent_train.csv")
    validation, valid_sha = load_split(args.data, "sent_valid.csv")
    with threadpool_limits(limits=1):
        train, slices, audit = leakage_audit(train, validation)
        models = train_models(train)
        probabilities = {name: model.predict_proba(validation["normalized"])
                         for name, model in models.items()}
    y = validation["label"].to_numpy()
    rows = []
    for name, mask in slices.items():
        if mask.any():
            for model, p in probabilities.items():
                rows.append({"slice": name, "model": model, **scores(y[mask], p[mask])})
    report = pd.DataFrame(rows)
    report.to_csv(args.output / "metrics.csv", index=False, float_format="%.8f")

    clean = slices["deduplicated"]
    word = probabilities["word_tfidf"][clean].argmax(axis=1)
    combined = probabilities["word_and_char"][clean].argmax(axis=1)
    audit.update({
        "dataset_revision": REVISION,
        "train_sha256": train_sha,
        "validation_sha256": valid_sha,
        "paired_bootstrap_macro_f1_difference_ci95": bootstrap_difference(y[clean], word, combined),
        "deduplicated_validation_classes": dict(zip(LABEL_NAMES, np.bincount(y[clean], minlength=3).tolist())),
    })
    (args.output / "run.json").write_text(json.dumps(audit, indent=2) + "\n")
    plot_confusion(y[clean], combined, args.output / "confusion_matrix.png")
    print(report.to_string(index=False))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
