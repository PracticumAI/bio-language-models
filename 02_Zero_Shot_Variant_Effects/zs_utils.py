"""
zs_utils.py -- helpers for the zero-shot variant-effect notebooks (ZS_01, ZS_02).

Keep this file in the same folder as the notebooks.

What lives here (so the notebooks can stay focused on the story):
  * finding data: look in "pre-staged" directories first, download only if the files are
    missing
  * loading ProteinGym assays and checking them against the reference sequence
  * masked-language-model scoring (ESM-2 and ProtBERT): masked marginals and wild-type
    marginals
  * small statistics helpers (Spearman with bootstrap CI, AUC with bootstrap CI)
  * fetching UniProt feature annotations (active site, binding site, ...)
"""

from __future__ import annotations

import os
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# the 20 standard amino acids (column order of every score matrix)
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}

# ProteinGym: public benchmark of deep mutational scanning (DMS) experiments.
PROTEINGYM_VERSION = "v1.3"
PROTEINGYM_ZIP = "DMS_ProteinGym_substitutions.zip"
PROTEINGYM_ZIP_URL = f"https://marks.hms.harvard.edu/proteingym/ProteinGym_{PROTEINGYM_VERSION}/{PROTEINGYM_ZIP}"
PROTEINGYM_REF_NAME = "DMS_substitutions.csv"
PROTEINGYM_REF_URL = (
    "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/"
    "reference_files/DMS_substitutions.csv"
)
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"


# ======================================================================================
# 1. Finding data: pre-staged directories first, download only if missing
# ======================================================================================
def clean_dirs(dirs) -> list:
    """
    Drop empty/None entries and duplicates, expand ~ and environment
    variables, keep order.
    """
    out, seen = [], set()
    for d in dirs:
        if not d:
            continue
        p = Path(os.path.expandvars(str(d))).expanduser()
        if str(p) not in seen:
            seen.add(str(p))
            out.append(p)
    return out


def _candidate_paths(filename: str, base: Path):
    """Places inside a pre-staged directory where an assay file might live."""
    yield base / filename
    yield base / "proteingym" / filename
    yield base / "DMS_ProteinGym_substitutions" / filename
    yield base / "proteingym" / "DMS_ProteinGym_substitutions" / filename


def find_prestaged(filename: str, search_dirs) -> Path | None:
    """
    Return the first existing copy of `filename` in any pre-staged
    directory, else None."""
    for base in clean_dirs(search_dirs):
        if not base.is_dir():
            continue
        for p in _candidate_paths(filename, base):
            if p.is_file():
                return p
    return None


def _find_prestaged_zip(search_dirs) -> Path | None:
    for base in clean_dirs(search_dirs):
        for p in (base / PROTEINGYM_ZIP, base / "proteingym" / PROTEINGYM_ZIP):
            if p.is_file():
                return p
    return None


def _extract_from_zip(zip_path: Path, wanted: list, dest: Path) -> list:
    """
    Extract only the wanted CSV files (matched by file name) from a big zip.
    Returns names found.
    """
    found = []
    with zipfile.ZipFile(zip_path) as z:
        members = {Path(n).name: n for n in z.namelist() if n.endswith(".csv")}
        for name in wanted:
            if name in members:
                with z.open(members[name]) as src, open(dest / name, "wb") as out:
                    out.write(src.read())
                found.append(name)
    return found


def download_file(url: str, dest: Path, chunk_mb: int = 1, log=print) -> Path:
    """
    Stream a download to `dest` (via a .part file so a half-finished download is never
    mistaken for a good one).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done, next_report = 0, 50 * 2**20
        with open(part, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_mb * 2**20):
                f.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    log(
                        f"   ... {done / 2**20:,.0f} MB"
                        + (f" of {total / 2**20:,.0f} MB" if total else "")
                    )
                    next_report += 50 * 2**20
    part.replace(dest)
    return dest


def locate_or_download_assays(filenames, search_dirs, local_dir, log=print) -> dict:
    """
    For every assay file name, find a usable copy. Order of preference:
      1. a pre-staged directory (a plain CSV, or the ProteinGym zip sitting in one)
      2. the local data folder from an earlier run
      3. download the ProteinGym zip once, keep only the CSVs we need
    Returns {filename: Path}. Raises a clear error (with manual
    instructions) if nothing works.
    """
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    found, missing = {}, []

    for name in filenames:
        p = find_prestaged(name, search_dirs)
        if p is not None:
            log(f"✅ {name}: pre-staged copy at {p}")
            found[name] = p
        elif (local_dir / name).is_file():
            log(f"✅ {name}: already downloaded at {local_dir / name}")
            found[name] = local_dir / name
        else:
            missing.append(name)

    if missing:
        zip_path = _find_prestaged_zip(search_dirs)
        if zip_path is not None:
            log(f"📦 Using the pre-staged ProteinGym zip {zip_path}")
        else:
            zip_path = local_dir / PROTEINGYM_ZIP
            if not zip_path.is_file():
                log(
                    f"⬇️  {len(missing)} file(s) not pre-staged; downloading the ProteinGym zip (one time, can be large):"
                )
                log(f"   {PROTEINGYM_ZIP_URL}")
                try:
                    download_file(PROTEINGYM_ZIP_URL, zip_path, log=log)
                except Exception as e:  # network, firewall, server down ...
                    raise RuntimeError(
                        f"Could not download {PROTEINGYM_ZIP} ({e}).\n"
                        f"Fix: download it by hand (see the ProteinGym README, version {PROTEINGYM_VERSION}) and "
                        f"either unzip it into one of the PRESTAGED_DIRS or put the zip itself there, "
                        f"then re-run this cell."
                    ) from None
        got = _extract_from_zip(zip_path, missing, local_dir)
        for name in got:
            log(f"✅ {name}: extracted to {local_dir / name}")
            found[name] = local_dir / name
        still = [n for n in missing if n not in found]
        if still:
            raise FileNotFoundError(f"Not found inside {zip_path}: {still}")
        if zip_path.parent == local_dir and zip_path.name == PROTEINGYM_ZIP:
            try:
                zip_path.unlink()  # the CSVs we need are extracted; save disk space
                log("🧹 Removed the downloaded zip (extracted CSVs kept).")
            except OSError:
                pass
    return found


def load_reference(search_dirs, local_dir, log=print) -> pd.DataFrame:
    """
    The ProteinGym reference table (one row per assay: wild-type sequence, UniProt id,
    ...).
    """
    local_dir = Path(local_dir)
    p = find_prestaged(PROTEINGYM_REF_NAME, search_dirs) or (
        local_dir / PROTEINGYM_REF_NAME
    )
    if not p.is_file():
        log(f"⬇️  Downloading the ProteinGym reference table: {PROTEINGYM_REF_URL}")
        download_file(PROTEINGYM_REF_URL, p)
    else:
        log(f"✅ reference table: {p}")
    return pd.read_csv(p)


_MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def load_assay(path, wt_seq: str, max_variants: int | None = None, seed: int = 0):
    """
    Load one ProteinGym assay, keep SINGLE amino-acid substitutions only,
    and check every
    wild-type letter against the reference sequence (a wrong numbering
    offset would silently
    ruin everything downstream, so we verify instead of trusting).
    Returns (DataFrame with columns mutant,pos,wt,mut,DMS_score ; info dict).
    """
    raw = pd.read_csv(path)
    need = {"mutant", "DMS_score"}
    if not need.issubset(raw.columns):
        raise ValueError(f"{path}: expected columns {need}, found {list(raw.columns)}")
    n_all = len(raw)
    raw = raw[~raw["mutant"].astype(str).str.contains(":")].copy()  # drop multi-mutants
    parsed = raw["mutant"].astype(str).str.extract(_MUT_RE.pattern)
    raw = raw.assign(wt=parsed[0], pos=pd.to_numeric(parsed[1]), mut=parsed[2])
    raw = raw.dropna(subset=["wt", "pos", "mut", "DMS_score"]).copy()
    raw["pos"] = raw["pos"].astype(int)
    raw = raw[raw["wt"].isin(list(AA)) & raw["mut"].isin(list(AA))]
    in_range = raw["pos"].between(1, len(wt_seq))
    raw = raw[in_range]
    matches = np.array([wt_seq[p - 1] == w for p, w in zip(raw["pos"], raw["wt"])])
    frac = float(matches.mean()) if len(matches) else 0.0
    if frac < 0.999:
        raise ValueError(
            f"{Path(path).name}: only {frac:.1%} of mutants agree with the reference sequence at the stated "
            f"position -- the numbering offset is probably different. Not scoring it."
        )
    raw = raw.drop_duplicates(subset="mutant")
    df = raw[["mutant", "pos", "wt", "mut", "DMS_score"]].reset_index(drop=True)
    if max_variants is not None and len(df) > max_variants:
        df = df.sample(n=max_variants, random_state=seed).reset_index(drop=True)
    info = {
        "file": Path(path).name,
        "rows_in_file": n_all,
        "single_mutants_kept": len(df),
        "positions_covered": int(df["pos"].nunique()),
        "reference_length": len(wt_seq),
        "wt_check_pass_rate": round(frac, 4),
    }
    return df, info


def dms_matrix(df: pd.DataFrame, length: int) -> np.ndarray:
    """Position x amino-acid matrix of DMS scores (NaN where not measured)."""
    m = np.full((length, 20), np.nan)
    for p, a, s in zip(df["pos"], df["mut"], df["DMS_score"]):
        m[p - 1, AA_INDEX[a]] = s
    return m


# ======================================================================================
# 2. Models: masked-language-model scoring
# ======================================================================================
def resolve_device():
    import torch

    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def model_kind(name: str) -> str:
    """
    'esm' (ESM-2 family) or 'protbert' (Rostlab/prot_bert). They format
    sequences differently.
    """
    return "protbert" if "prot_bert" in name.lower() else "esm"


def load_mlm(name: str, device):
    """
    Load a tokenizer + masked-language model (with its language-model head)
    and freeze it.
    """
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    kind = model_kind(name)
    tok = AutoTokenizer.from_pretrained(name, do_lower_case=False)
    model = AutoModelForMaskedLM.from_pretrained(name).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    return tok, model, kind, n_params


def max_residues(model, kind: str) -> int:
    """
    Longest protein (in residues) this model can read, leaving room for the
    2 special tokens.
    """
    return int(model.config.max_position_embeddings) - 2 if kind == "esm" else 4094


def encode_sequence(tok, kind: str, seq: str):
    """Token ids for one protein: [special] + one token per residue + [special]."""
    text = " ".join(seq) if kind == "protbert" else seq
    ids = tok(text, return_tensors="pt", add_special_tokens=True)["input_ids"][0]
    if len(ids) != len(seq) + 2:
        raise ValueError(
            f"Tokenizer did not give 1 token per residue ({len(ids)} tokens for {len(seq)} residues)."
        )
    return ids


def amino_acid_token_ids(tok) -> list:
    ids = tok.convert_tokens_to_ids(list(AA))
    if any(i is None or i == tok.unk_token_id for i in ids):
        raise ValueError("Tokenizer is missing some of the 20 amino-acid tokens.")
    return ids


def _log_probs_20(model, ids_batch, rows, cols, aa_ids, device):
    """
    Forward pass; log-softmax over the WHOLE vocabulary at (row, col), then
    keep the 20 amino acids.
    """
    import torch

    logits = model(input_ids=ids_batch.to(device)).logits  # (batch, tokens, vocab)
    picked = logits[torch.arange(len(rows)), cols]  # (batch, vocab)
    logp = torch.log_softmax(picked.float(), dim=-1)
    return logp[:, aa_ids].cpu().numpy()


def masked_marginals(
    model, tok, kind, seq, device, batch_size=16, positions=None, progress=None
):
    """
    The thorough way. For every position: hide that residue with the mask
    token and ask the model
    what it expects there. Returns an (L, 20) matrix of log-probabilities (columns
    follow AA).
    Positions not requested stay NaN.
    """
    import torch

    L = len(seq)
    if L > max_residues(model, kind):
        raise ValueError(
            f"Sequence of {L} residues is longer than this model can read ({max_residues(model, kind)})."
        )
    ids = encode_sequence(tok, kind, seq)
    aa_ids = amino_acid_token_ids(tok)
    positions = list(range(L)) if positions is None else list(positions)
    out = np.full((L, 20), np.nan)
    iterator = range(0, len(positions), batch_size)
    if progress is not None:
        iterator = progress(iterator)
    with torch.no_grad():
        for s in iterator:
            chunk = positions[s : s + batch_size]
            batch = ids.unsqueeze(0).repeat(len(chunk), 1)
            for r, p in enumerate(chunk):
                batch[r, p + 1] = (
                    tok.mask_token_id
                )  # +1: skip the leading special token
            cols = torch.tensor([p + 1 for p in chunk])
            out[chunk] = _log_probs_20(
                model, batch, list(range(len(chunk))), cols, aa_ids, device
            )
    return out


def wt_marginals(model, tok, kind, seq, device):
    """
    The cheap way: ONE forward pass over the intact wild-type sequence; read the model's
    opinion at every position without hiding anything. Returns an (L, 20)
    log-probability matrix.
    """
    import torch

    L = len(seq)
    if L > max_residues(model, kind):
        raise ValueError(
            f"Sequence of {L} residues is longer than this model can read."
        )
    ids = encode_sequence(tok, kind, seq).unsqueeze(0)
    aa_ids = amino_acid_token_ids(tok)
    with torch.no_grad():
        logits = model(input_ids=ids.to(device)).logits[
            0, 1 : L + 1
        ]  # drop the two special tokens
        logp = torch.log_softmax(logits.float(), dim=-1)[:, aa_ids]
    return logp.cpu().numpy()


def variant_scores(df: pd.DataFrame, logp: np.ndarray) -> np.ndarray:
    """
    Zero-shot score of each variant: log p(mutant residue) - log p(wild-type
    residue) at its position.
    """
    pos = df["pos"].to_numpy() - 1
    mut = df["mut"].map(AA_INDEX).to_numpy()
    wt = df["wt"].map(AA_INDEX).to_numpy()
    return logp[pos, mut] - logp[pos, wt]


def position_stats(logp: np.ndarray, seq: str) -> pd.DataFrame:
    """
    Per-position summary of a (L, 20) log-probability matrix: wt
    probability, entropy, top guess.
    """
    p = np.exp(logp)
    p = p / p.sum(axis=1, keepdims=True)  # renormalize over the 20 amino acids
    entropy = -(p * np.log(np.clip(p, 1e-12, None))).sum(
        axis=1
    )  # nats; max is ln(20) = 3.0
    wt_idx = np.array([AA_INDEX.get(a, 0) for a in seq])
    return pd.DataFrame(
        {
            "pos": np.arange(1, len(seq) + 1),
            "wt": list(seq),
            "p_wt": p[np.arange(len(seq)), wt_idx],
            "entropy": entropy,
            "top_guess": [AA[i] for i in p.argmax(axis=1)],
        }
    )


def top_predictions(logp_row: np.ndarray, k: int = 5) -> list:
    p = np.exp(logp_row)
    p = p / p.sum()
    order = np.argsort(-p)[:k]
    return [(AA[i], float(p[i])) for i in order]


# ---- caching of expensive score matrices
# ------------------------------------------------------
def cache_path(results_dir, model_name: str, dms_id: str, method: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
    d = Path(results_dir) / "zs_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{safe}__{dms_id}__{method}.npy"


def get_logp(results_dir, model_name, dms_id, method, compute_fn, seq):
    """
    Load a cached score matrix, or compute and save it. The cache key
    includes a hash of the sequence.
    """
    import hashlib

    h = hashlib.sha256(seq.encode()).hexdigest()[:8]
    path = cache_path(results_dir, model_name, f"{dms_id}-{h}", method)
    if path.is_file():
        return np.load(path), True
    arr = compute_fn()
    np.save(path, arr)
    return arr, False


# ======================================================================================
# 3. Statistics
# ======================================================================================
def spearman(x, y) -> float:
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.nanstd(x[ok]) == 0 or np.nanstd(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok])[0])


def spearman_ci(x, y, n_boot=1000, seed=0, alpha=0.05):
    """
    Spearman correlation with a percentile-bootstrap confidence interval (resampling
    variants).
    """
    from scipy.stats import rankdata

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    rho = spearman(x, y)
    rng = np.random.default_rng(seed)
    n = len(x)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        rx, ry = rankdata(x[i]), rankdata(y[i])
        boots[b] = (
            np.corrcoef(rx, ry)[0, 1] if rx.std() > 0 and ry.std() > 0 else np.nan
        )
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return rho, float(lo), float(hi)


def auc_ci(y_true, score, n_boot=1000, seed=0, alpha=0.05):
    """
    ROC AUC with a bootstrap CI. Needs both classes present in every resample (others
    are skipped).
    """
    from sklearn.metrics import roc_auc_score

    y_true, score = np.asarray(y_true).astype(int), np.asarray(score, float)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan"), float("nan"), float("nan")
    auc = float(roc_auc_score(y_true, score))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y_true[i].min() == y_true[i].max():
            continue
        boots.append(roc_auc_score(y_true[i], score[i]))
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return auc, float(lo), float(hi)


def auc_permutation_p(y_true, score, n_perm=2000, seed=0):
    """
    One-sided p-value: how often does a random choice of the same number of positions do
    at least as well?
    """
    from sklearn.metrics import roc_auc_score

    y_true, score = np.asarray(y_true).astype(int), np.asarray(score, float)
    obs = roc_auc_score(y_true, score)
    rng = np.random.default_rng(seed)
    ge = sum(
        roc_auc_score(rng.permutation(y_true), score) >= obs for _ in range(n_perm)
    )
    return (ge + 1) / (n_perm + 1)


def blosum62_scores(df: pd.DataFrame):
    """
    Classic substitution-matrix baseline (needs biopython). Returns None if
    biopython is missing.
    """
    try:
        from Bio.Align import substitution_matrices
    except ImportError:
        return None
    m = substitution_matrices.load("BLOSUM62")
    return np.array([m[w][u] for w, u in zip(df["wt"], df["mut"])], dtype=float)


# ======================================================================================
# 4. UniProt feature annotations
# ======================================================================================
FUNCTIONAL_FEATURE_TYPES = ("Active site", "Binding site", "Metal binding", "Site")


def fetch_uniprot_entry(entry_name: str, retries: int = 5) -> dict:
    """
    Fetch the UniProt record for an entry name such as BLAT_ECOLX (sequence + feature
    table).
    """
    params = {
        "query": f"(id:{entry_name}) AND (reviewed:true)",
        "format": "json",
        "size": 1,
    }
    last = "no response"
    for attempt in range(retries):
        try:
            r = requests.get(UNIPROT_SEARCH, params=params, timeout=60)
            if r.status_code == 200:
                results = r.json().get("results", [])
                if not results:
                    raise LookupError(
                        f"UniProt has no reviewed entry named {entry_name}."
                    )
                return results[0]
            last = f"HTTP {r.status_code}"
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except (requests.ConnectionError, requests.Timeout) as e:
            last = type(e).__name__
        time.sleep(min(2**attempt, 30))
    raise RuntimeError(
        f"UniProt request failed after {retries} attempts (last problem: {last})."
    )


def uniprot_functional_features(entry: dict) -> pd.DataFrame:
    """
    One row per annotated residue range of functional interest (active site, binding
    site, metal, site).
    """
    rows = []
    for f in entry.get("features", []):
        if f.get("type") not in FUNCTIONAL_FEATURE_TYPES:
            continue
        loc = f.get("location", {})
        try:
            start, end = int(loc["start"]["value"]), int(loc["end"]["value"])
        except (KeyError, TypeError, ValueError):
            continue
        ligand = (f.get("ligand") or {}).get("name", "")
        rows.append(
            {
                "type": f["type"],
                "start": start,
                "end": end,
                "description": f.get("description", ""),
                "ligand": ligand,
            }
        )
    return pd.DataFrame(rows, columns=["type", "start", "end", "description", "ligand"])


def annotated_positions(features: pd.DataFrame, length: int) -> np.ndarray:
    """
    Boolean vector (length L): True where a residue sits inside any
    functional feature."""
    mask = np.zeros(length, dtype=bool)
    for s, e in zip(features["start"], features["end"]):
        mask[max(s, 1) - 1 : min(e, length)] = True
    return mask
