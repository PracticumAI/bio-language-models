"""
pfam_utils.py -- shared plumbing for the Pfam notebooks (Dr. Rivera's field notebooks).

The notebooks keep all the *teaching* code (tokenizing, embedding, training, evaluating)
in plain sight. This module only holds the bookkeeping that would otherwise be
copy-pasted
four times:

    * dataset manifest  -> a fingerprint ("dataset_id") of the sealed train/val/test
      files
    * run log           -> one JSON record per model run, tied to a dataset_id
      (pfam_summary.json)
    * saved predictions -> so the final notebook can compare models on *identical* test
      proteins
    * bootstrap CIs     -> "how sure are we?" for accuracy / macro-F1 (and paired
      differences)
    * embedding map     -> t-SNE picture of an embedding space

Keep this file next to the notebooks (same folder).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = "./pfam_data_prep"
RESULTS_DIR = "./pfam_results"
MANIFEST_NAME = "dataset_manifest.json"
SPLIT_FILES = ("train.csv", "val.csv", "test.csv")


# --------------------------------------------------------------------------------------
# Dataset manifest: the "seal" on the exam
# --------------------------------------------------------------------------------------
def sha256_file(path) -> str:
    """
    SHA-256 of a file's content, ignoring Windows/Unix line-ending differences (CRLF vs
    LF).
    """
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def write_manifest(data_dir: str = DATA_DIR, **info) -> dict:
    """
    Fingerprint train/val/test.csv and store it (plus free-form `info`) as a
    manifest."""
    hashes = {name: sha256_file(os.path.join(data_dir, name)) for name in SPLIT_FILES}
    dataset_id = hashlib.sha256(
        "".join(hashes[n] for n in SPLIT_FILES).encode()
    ).hexdigest()[:12]
    manifest = {
        "dataset_id": dataset_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files_sha256": hashes,
        **info,
    }
    with open(os.path.join(data_dir, MANIFEST_NAME), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def load_manifest(data_dir: str = DATA_DIR, verify: bool = True) -> dict:
    """
    Load the manifest; with verify=True, make sure the CSVs still match their
    fingerprint.
    """
    path = os.path.join(data_dir, MANIFEST_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No {MANIFEST_NAME} in {data_dir}. Run notebook 01 (data preparation) first."
        )
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    if verify:
        for name in SPLIT_FILES:
            current = sha256_file(os.path.join(data_dir, name))
            if current != manifest["files_sha256"][name]:
                raise RuntimeError(
                    f"{name} has changed since the dataset was sealed (dataset_id "
                    f"{manifest['dataset_id']}). Re-run notebook 01, or restore the original file."
                )
    return manifest


# --------------------------------------------------------------------------------------
# Metrics with uncertainty
# --------------------------------------------------------------------------------------
def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """
    Macro-F1 over the classes present in y_true or y_pred (same convention
    as sklearn)."""
    tp = np.bincount(y_true[y_true == y_pred], minlength=n_classes)
    pred_n = np.bincount(y_pred, minlength=n_classes)
    true_n = np.bincount(y_true, minlength=n_classes)
    denom = pred_n + true_n
    present = denom > 0
    return float(np.mean(2 * tp[present] / denom[present]))


def _metrics(y_true, y_pred, n_classes) -> dict:
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": _macro_f1(y_true, y_pred, n_classes),
    }


def bootstrap_ci(
    y_true, y_pred, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """
    Percentile bootstrap over test proteins.
    Returns {"accuracy": (point, lo, hi), "macro_f1": (point, lo, hi)}.
    Labels must be integer-coded.
    """
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    k = int(max(y_true.max(), y_pred.max())) + 1
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples = {"accuracy": [], "macro_f1": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = _metrics(y_true[idx], y_pred[idx], k)
        for key in samples:
            samples[key].append(m[key])
    point = _metrics(y_true, y_pred, k)
    out = {}
    for key, vals in samples.items():
        lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
        out[key] = (point[key], float(lo), float(hi))
    return out


def paired_bootstrap_diff(
    y_true, pred_a, pred_b, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """
    Paired bootstrap of (model A - model B) on the *same* test proteins.
    Returns {"accuracy": (diff, lo, hi), "macro_f1": (diff, lo, hi)}.
    If the interval contains 0, the data cannot tell the two models apart.
    """
    y_true = np.asarray(y_true, dtype=int)
    pred_a, pred_b = np.asarray(pred_a, dtype=int), np.asarray(pred_b, dtype=int)
    k = int(max(y_true.max(), pred_a.max(), pred_b.max())) + 1
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = {"accuracy": [], "macro_f1": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ma = _metrics(y_true[idx], pred_a[idx], k)
        mb = _metrics(y_true[idx], pred_b[idx], k)
        for key in diffs:
            diffs[key].append(ma[key] - mb[key])
    pa, pb = _metrics(y_true, pred_a, k), _metrics(y_true, pred_b, k)
    out = {}
    for key, vals in diffs.items():
        lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
        out[key] = (pa[key] - pb[key], float(lo), float(hi))
    return out


# --------------------------------------------------------------------------------------
# Run log and saved predictions
# --------------------------------------------------------------------------------------
def environment_info(device: str | None = None) -> dict:
    def pkg(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    info = {
        "python": platform.python_version(),
        "torch": pkg("torch"),
        "transformers": pkg("transformers"),
        "scikit-learn": pkg("scikit-learn"),
        "gpu_name": None,
    }
    if device == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                info["gpu_name"] = torch.cuda.get_device_name()
        except ImportError:
            pass
    return info


def new_run_header() -> dict:
    return {
        "schema_version": 2,
        "run_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


def load_run_log(log_path) -> list:
    """
    Read the run log. Tolerates a single JSON object, a list, or consecutive objects
    (older notebooks).
    """
    path = Path(log_path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    try:
        existing = json.loads(text)
        return existing if isinstance(existing, list) else [existing]
    except json.JSONDecodeError:
        runs, decoder, i = [], json.JSONDecoder(), 0
        while i < len(text):
            while i < len(text) and (text[i].isspace() or text[i] == ","):
                i += 1
            if i >= len(text):
                break
            item, i = decoder.raw_decode(text, i)
            runs.extend(item if isinstance(item, list) else [item])
        return runs


def log_run(summary: dict, log_path) -> str:
    """Append one run record to the shared run log (atomic write)."""
    for key in ("dataset_id", "model", "metrics"):
        if key not in summary:
            raise KeyError(f"run summary is missing '{key}'")
    path = Path(log_path)
    log = load_run_log(path)
    log.append(summary)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)
    return str(path)


def save_predictions(
    model_family: str,
    accessions,
    y_true_labels,
    y_pred_labels,
    results_dir: str = RESULTS_DIR,
) -> str:
    """
    Store test-set predictions (Pfam ids as strings) so models can be
    compared protein by protein.
    """
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"preds_{_slug(model_family)}.csv")
    pd.DataFrame(
        {
            "accession": list(accessions),
            "y_true": list(y_true_labels),
            "y_pred": list(y_pred_labels),
        }
    ).to_csv(path, index=False)
    return path


def load_predictions(model_family: str, results_dir: str = RESULTS_DIR) -> pd.DataFrame:
    return pd.read_csv(os.path.join(results_dir, f"preds_{_slug(model_family)}.csv"))


def load_run_table(dataset_id: str, log_path) -> pd.DataFrame:
    """
    Latest run of each model family on *this* dataset (runs on other datasets are
    ignored).
    """
    rows = []
    for run in load_run_log(log_path):
        if run.get("dataset_id") != dataset_id:
            continue
        m, v, t = run["model"], run["metrics"]["validation"], run["metrics"]["test"]
        ci = t.get("ci95", {})
        rows.append(
            {
                "model": m["family"],
                "params_M": m.get("n_params_millions"),
                "emb_dim": m.get("embedding_dim"),
                "val_accuracy": v["accuracy"],
                "val_macro_f1": v["macro_f1"],
                "test_accuracy": t["accuracy"],
                "acc_lo": (ci.get("accuracy") or [np.nan, np.nan])[0],
                "acc_hi": (ci.get("accuracy") or [np.nan, np.nan])[1],
                "test_macro_f1": t["macro_f1"],
                "f1_lo": (ci.get("macro_f1") or [np.nan, np.nan])[0],
                "f1_hi": (ci.get("macro_f1") or [np.nan, np.nan])[1],
                "best_epoch": run.get("training", {}).get("best_epoch"),
                "timestamp_utc": run["timestamp_utc"],
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("timestamp_utc")
    return df.drop_duplicates(subset="model", keep="last").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Picture: a 2-D map of an embedding space
# --------------------------------------------------------------------------------------
def plot_embedding_map(
    X,
    labels,
    title: str,
    n_highlight: int = 8,
    seed: int = 42,
    perplexity: float = 30.0,
):
    """
    t-SNE of X. Everything is gray except `n_highlight` randomly chosen
    families (the same
    families for every model, because the choice depends only on `seed` and the label
    set).
    """
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    X, labels = np.asarray(X), np.asarray(labels)
    rng = np.random.default_rng(seed)
    families = np.unique(labels)
    chosen = rng.choice(families, size=min(n_highlight, len(families)), replace=False)
    xy = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=min(perplexity, max(5.0, (len(X) - 1) / 3)),
        random_state=seed,
    ).fit_transform(X)

    fig, ax = plt.subplots(figsize=(7, 6))
    other = ~np.isin(labels, chosen)
    ax.scatter(xy[other, 0], xy[other, 1], s=6, c="#c8c8c8", label="other families")
    cmap = plt.get_cmap("tab10")
    for i, fam in enumerate(sorted(chosen)):
        m = labels == fam
        ax.scatter(xy[m, 0], xy[m, 1], s=16, color=cmap(i), label=str(fam))
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=7, frameon=False, markerscale=1.4, loc="best")
    plt.tight_layout()
    plt.show()
    return xy
