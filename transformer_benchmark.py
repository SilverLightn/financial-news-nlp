"""Fixed frozen MiniLM embeddings vs sparse TF-IDF on financial sentiment."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from main import (REVISION, bootstrap_difference, char_features, leakage_audit, load_split, scores,
                  word_features)

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILE = "onnx/model_quint8_avx2.onnx"
MAX_LENGTH = 128
BATCH_SIZE = 64


def fetch_model(cache, relative):
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / Path(relative).name
    if not file.exists():
        temporary = file.with_suffix(file.suffix + ".tmp")
        urlretrieve(f"https://huggingface.co/{MODEL}/resolve/{MODEL_REVISION}/{relative}",
                    temporary)
        temporary.replace(file)
    return file


def masked_mean(hidden, attention_mask):
    mask = attention_mask[..., None]
    pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
    return normalize(pooled)


def embed(texts, model_cache, threads=2):
    # Optional dependencies are imported only for transformer inference.
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model_path = fetch_model(model_cache, MODEL_FILE)
    tokenizer_path = fetch_model(model_cache, "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    embeddings = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = tokenizer.encode_batch(texts[start:start+BATCH_SIZE])
        ids = np.asarray([item.ids for item in batch], dtype=np.int64)
        mask = np.asarray([item.attention_mask for item in batch], dtype=np.int64)
        type_ids = np.asarray([item.type_ids for item in batch], dtype=np.int64)
        available = {"input_ids": ids, "attention_mask": mask, "token_type_ids": type_ids}
        inputs = {v.name: available[v.name] for v in session.get_inputs()}
        hidden = session.run(["last_hidden_state"], inputs)[0]
        embeddings.append(masked_mean(hidden, mask).astype(np.float32))
    return np.concatenate(embeddings), {"model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                                        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()}


def classifiers(train, valid, embeddings):
    n = len(train)
    features = FeatureUnion([("word", word_features()), ("char", char_features())])
    sparse_train = features.fit_transform(train.normalized)
    sparse_valid = features.transform(valid.normalized)
    dense_train, dense_valid = embeddings[:n], embeddings[n:]
    options = {
        "word_and_char": (sparse_train, sparse_valid),
        "frozen_minilm": (dense_train, dense_valid),
        "hybrid": (sparse.hstack([sparse_train, sparse.csr_matrix(dense_train)], format="csr"),
                   sparse.hstack([sparse_valid, sparse.csr_matrix(dense_valid)], format="csr")),
    }
    probabilities = {}
    for name, (fit, evaluate) in options.items():
        classifier = LogisticRegression(C=4., max_iter=400, random_state=42)
        classifier.fit(fit, train.label)
        probabilities[name] = classifier.predict_proba(evaluate)
    return probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/transformer"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train, train_sha = load_split(args.data, "sent_train.csv")
    valid, valid_sha = load_split(args.data, "sent_valid.csv")
    with threadpool_limits(limits=1):
        train, slices, diagnostics = leakage_audit(train, valid)
        texts = train.normalized.tolist() + valid.normalized.tolist()
        embeddings, hashes = embed(texts, args.data / "minilm", threads=args.threads)
        probabilities = classifiers(train, valid, embeddings)
    y = valid.label.to_numpy()
    rows = [{"slice": name, "model": model, **scores(y[mask], p[mask])}
            for name, mask in slices.items() if mask.any()
            for model, p in probabilities.items()]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.output / "metrics.csv", index=False, float_format="%.8f")
    meta = {"dataset_revision": REVISION, "train_sha256": train_sha, "validation_sha256": valid_sha,
            "model": MODEL, "model_revision": MODEL_REVISION, "model_file": MODEL_FILE,
            "max_length": MAX_LENGTH, "embedding_dimension": embeddings.shape[1],
            "logistic_C": 4., "pooling": "attention-mask mean then L2 normalization",
            "model_frozen": True, **hashes, "audit": diagnostics,
            "hybrid_vs_sparse_clean_macro_f1_difference_ci95": bootstrap_difference(
                y[slices["deduplicated"]],
                probabilities["word_and_char"][slices["deduplicated"]].argmax(axis=1),
                probabilities["hybrid"][slices["deduplicated"]].argmax(axis=1)),
            "note": "The general-purpose pretraining corpus was not audited for overlaps with this dataset."}
    (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(metrics.to_string(index=False))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
