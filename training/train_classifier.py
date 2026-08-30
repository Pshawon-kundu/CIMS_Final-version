"""
training/train_classifier.py
----------------------------
Training + evaluation pipeline for the encoder-based risk classifier.

What it does
============
1. Loads the synthetic scenario dataset (data/scenario_dataset.json).
2. Splits into train / validation (stratified-ish, deterministic).
3. Extracts embeddings with the configured encoder.
4. Trains the classification head (centroid by default; sklearn if available).
5. Evaluates on the held-out split:
       - Accuracy
       - Precision (macro)
       - Recall (macro)
       - F1-score (macro)
       - Confusion matrix
6. Saves the model artifact (encoder config + head weights) to
   models/artifacts/classifier.json.

Run:
    python training/train_classifier.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

# Ensure the CIMS package root is importable when run as a script.
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.config import ModelConfig, load_config
from models.encoder import load_encoder
from models.classifier import build_classifier, CentroidClassifier, SklearnClassifier


def stratified_split(texts, labels, val_ratio=0.25, seed=42):
    """Deterministic per-class split into train / val index lists."""
    rng = seed
    by_class = defaultdict(list)
    for i, lab in enumerate(labels):
        by_class[lab].append(i)

    train_idx, val_idx = [], []
    for lab, idxs in by_class.items():
        # simple deterministic shuffle
        s = list(idxs)
        for _ in range(seed % 7 + 1):
            s = s[1:] + s[:1]
        n_val = max(1, int(round(len(s) * val_ratio))) if len(s) > 1 else 0
        val_idx.extend(s[:n_val])
        train_idx.extend(s[n_val:])
    return train_idx, val_idx


def _eval_metrics(y_true, y_pred, labels):
    """Compute accuracy, macro P/R/F1 and a confusion matrix dict."""
    n = len(y_true)
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n if n else 0.0

    # per-class counts
    tp = Counter(); fp = Counter(); fn = Counter()
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1

    precisions, recalls, f1s = [], [], []
    for lab in labels:
        p = tp[lab] + fp[lab]
        r = tp[lab] + fn[lab]
        precision = tp[lab] / p if p else 0.0
        recall = tp[lab] / r if r else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    k = len(labels) or 1
    macro_p = sum(precisions) / k
    macro_r = sum(recalls) / k
    macro_f1 = sum(f1s) / k

    # confusion matrix: rows = true, cols = pred
    cm = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    return {
        "accuracy": acc,
        "precision_macro": macro_p,
        "recall_macro": macro_r,
        "f1_macro": macro_f1,
        "per_class": {
            lab: {
                "precision": precisions[i],
                "recall": recalls[i],
                "f1": f1s[i],
                "support": sum(1 for x in y_true if x == lab),
            }
            for i, lab in enumerate(labels)
        },
        "confusion_matrix": cm,
    }


def main(config: ModelConfig | None = None):
    config = config or load_config()
    print(f"[train] encoder={config.encoder_name}  head={config.classifier_type}")

    dataset_path = Path(config.dataset_path)
    with open(dataset_path) as f:
        data = json.load(f)
    texts = [item["text"] for item in data]
    labels = [str(item["label"]).upper() for item in data]
    print(f"[train] dataset: {len(texts)} examples, "
          f"classes={dict(Counter(labels))}")

    train_idx, val_idx = stratified_split(texts, labels)
    train_texts = [texts[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_texts = [texts[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    print(f"[train] split: {len(train_texts)} train / {len(val_texts)} val")

    enc = load_encoder(config)
    print(f"[train] encoder '{enc.name}' dim={enc.dimension}")

    X_train = [enc.encode(t) for t in train_texts]
    clf = build_classifier(config)
    clf.train(X_train, train_labels)
    print(f"[train] trained head '{type(clf).__name__}'")

    # Evaluate on validation split.
    if val_texts:
        X_val = [enc.encode(t) for t in val_texts]
        preds = [p[0] for p in clf.predict_proba(X_val)]
        metrics = _eval_metrics(val_labels, preds, config.labels)
    else:
        # tiny dataset: report train metrics so we still get a signal
        preds = [p[0] for p in clf.predict_proba(X_train)]
        metrics = _eval_metrics(train_labels, preds, config.labels)
        metrics["note"] = "dataset too small to hold out; metrics are on train"

    # Save artifact: encoder config + head payload. We serialise the head
    # ourselves so the artifact is self-contained and dependency-free.
    artifact = {
        "encoder_config": config.to_dict(),
        "labels": config.labels,
        "trained_at": "training/train_classifier.py",
    }
    if isinstance(clf, SklearnClassifier):
        artifact["classifier_type"] = "sklearn"
        # reuse classifier.save payload
        import io, tempfile
        tmp = Path(config.artifact_path)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        clf.save(str(tmp))
        saved = json.loads(tmp.read_text())
        artifact.update(saved)
    else:
        artifact["classifier_type"] = "centroid"
        artifact["temperature"] = getattr(clf, "temperature", config.temperature)
        artifact["centroids"] = {
            k: (v if v is not None else []) for k, v in clf.centroids.items()
        }
        artifact["priors"] = clf.priors

    out = Path(config.artifact_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2))
    print(f"[train] artifact saved -> {out}")

    print("\n=== Evaluation (validation split) ===")
    print(f"  accuracy        : {metrics['accuracy']:.3f}")
    print(f"  precision (macro): {metrics['precision_macro']:.3f}")
    print(f"  recall (macro)   : {metrics['recall_macro']:.3f}")
    print(f"  f1 (macro)       : {metrics['f1_macro']:.3f}")
    print("  confusion matrix (rows=true, cols=pred):")
    labels_order = config.labels
    header = "        " + "".join(f"{l:>10}" for l in labels_order)
    print(header)
    for t in labels_order:
        row = "".join(f"{metrics['confusion_matrix'][t][p]:>10}" for p in labels_order)
        print(f"  {t:>6} {row}")

    return {"artifact": str(out), "metrics": metrics}


if __name__ == "__main__":
    main()
