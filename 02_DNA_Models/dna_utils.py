"""
dna_utils.py -- helpers for the DNA-model notebooks (used by the DNA_Models notebooks).

Keep this file in the same folder as the notebooks.

What lives here (so the notebooks can stay focused on the story):
  * finding data: look in "pre-staged" directories first, download only if the files are
    missing
  * loading the Kircher et al. 2019 saturation-mutagenesis MPRA table and rebuilding
    each element's sequence
  * zero-shot scoring of single-nucleotide variants with
        - Nucleotide Transformer (masked language model over non-overlapping 6-mers)
        - HyenaDNA (causal language model over single nucleotides)
        - NTv3 (masked language model over single nucleotides; kept from the retired DNA_05 notebook)
        - Evo 2 (causal language model over single nucleotides; optional, needs the
          `evo2` package and a CUDA GPU)
  * labeled DNA classification tasks (GenomicBenchmarks): pre-staged lookup, then
    download
  * plant regulatory-sequence tasks (Plant Genomic Benchmark: promoter / terminator
    strength, polyadenylation, ...):
    pre-staged lookup, then download; ridge-regression probes and regression statistics
    (added for DNA_04)
  * frozen embeddings from Nucleotide Transformer, DNABERT-2 and HyenaDNA; linear probes
    with confidence intervals
  * a small, dependency-free LoRA implementation and training loop (for the
    frozen-vs-fine-tuned comparison)
  * simple "no-AI" baselines (substitution type, GC change, CpG, distance from the edge)
  * small statistics helpers (Spearman with bootstrap CI, AUC with bootstrap CI)

Conventions used everywhere
  * sequences are the forward ("+") genomic strand of the reference genome (GRCh38 for
    the human MPRA data), 5'->3'
  * a score matrix has shape (L, 4): row = position in the element (0-based), column =
    ACGT (order of `BASES`)
  * "LLR" = log-likelihood ratio = log p(alternative) - log p(reference). Negative = the
    model finds the change surprising.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASES = "ACGT"
BASE_INDEX = {b: i for i, b in enumerate(BASES)}
_COMP = str.maketrans("ACGTN", "TGCAN")

# --------------------------------------------------------------------------------------
# The data: Kircher et al. 2019, Nature Communications 10:3583,
# doi:10.1038/s41467-019-11526-w
# Raw reads are in GEO GSE126550. The authors' web portal repository ships the processed
# table; we pin the URL
# to one exact commit so the file can never change under your feet.
# --------------------------------------------------------------------------------------
MPRA_COMMIT = "84e46a8df95d8c9758d0736470bb5f69a85eb816"
MPRA_FILE = "elements.tsv.gz"
MPRA_URL = f"https://raw.githubusercontent.com/kircherlab/MPRA_SaturationMutagenesis/{MPRA_COMMIT}/data/{MPRA_FILE}"

# name used in the table -> (gene/locus, kind, phenotype/disease, cell line used in the
# assay)
# (from the portal's element table; promoters are listed first)
ELEMENT_INFO = {
    "F9": ("F9", "promoter", "Hemophilia B", "HepG2"),
    "FOXE1": ("FOXE1", "promoter", "Thyroid cancer", "HeLa"),
    "GP1BA": ("GP1BB", "promoter", "Bernard-Soulier syndrome", "HEL 92.1.7"),
    "HBB": ("HBB", "promoter", "Thalassemia", "HEL 92.1.7"),
    "HBG1": ("HBG1", "promoter", "Hereditary persistence of fetal Hb", "HEL 92.1.7"),
    "HNF4A": ("HNF4A (P2)", "promoter", "MODY (diabetes)", "HEK293T"),
    "LDLR": ("LDLR", "promoter", "Familial hypercholesterolemia", "HepG2"),
    "MSMB": ("MSMB", "promoter", "Prostate cancer", "HEK293T"),
    "PKLR-24h": ("PKLR", "promoter", "Pyruvate kinase deficiency", "K562"),
    "TERT-HEK": ("TERT", "promoter", "Many cancers", "HEK293T"),
    "BCL11A": ("BCL11A +58", "enhancer", "Sickle cell disease", "HEL 92.1.7"),
    "IRF4": ("IRF4", "enhancer", "Human pigmentation", "SK-MEL-28"),
    "IRF6": ("IRF6", "enhancer", "Cleft lip", "HaCaT"),
    "MYCrs11986220": ("MYC rs11986220", "enhancer", "Many cancers", "LNCaP"),
    "MYCrs6983267": ("MYC rs6983267", "enhancer", "Many cancers", "HEK293T"),
    "RET": ("RET", "enhancer", "Hirschsprung disease", "Neuro-2a"),
    "SORT1": ("SORT1", "enhancer", "LDL cholesterol / heart attack", "HepG2"),
    "TCF7L2": ("TCF7L2", "enhancer", "Type 2 diabetes", "MIN6"),
    "UC88": ("UC88", "enhancer", "(ultra-conserved element)", "Neuro-2a"),
    "ZFAND3": ("ZFAND3", "enhancer", "Type 2 diabetes", "MIN6"),
    "ZRSh-13": ("ZRS", "enhancer", "Limb malformations", "NIH/3T3"),
}
PRIMARY_ELEMENTS = list(ELEMENT_INFO)

# repeat experiments of the same element (different replicate / time point / cell line).
# Used for the "ceiling" check.
REPLICATE_PAIRS = [
    ("LDLR", "LDLR.2"),
    ("PKLR-24h", "PKLR-48h"),
    ("SORT1", "SORT1.2"),
    ("ZRSh-13", "ZRSh-13h2"),
    ("TERT-HEK", "TERT-GBM"),
    ("TERT-HEK", "TERT-GSc"),
    ("TERT-GBM", "TERT-GAa"),
]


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


def find_prestaged(filename: str, search_dirs) -> Path | None:
    """Return the first existing copy of `filename` in any pre-staged
    directory (or a sub-folder named
    mpra / kircher_mpra / dna), else None."""
    for base in clean_dirs(search_dirs):
        if not base.is_dir():
            continue
        for sub in ("", "mpra", "kircher_mpra", "dna"):
            p = (base / sub / filename) if sub else (base / filename)
            if p.is_file():
                return p
    return None


def download_file(url: str, dest: Path, chunk_mb: int = 1, log=print) -> Path:
    """
    Stream a download to `dest` (via a .part file so a half-finished download is never
    mistaken for a good one).
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_mb * 2**20):
                f.write(chunk)
    part.replace(dest)
    return dest


def locate_or_download_mpra(search_dirs, local_dir, log=print) -> Path:
    """
    Order of preference: 1) a pre-staged directory  2) the local data folder (earlier
    run)  3) download (~3 MB).
    """
    local_dir = Path(local_dir)
    p = find_prestaged(MPRA_FILE, search_dirs)
    if p is not None:
        log(f"✅ {MPRA_FILE}: pre-staged copy at {p}")
        return p
    dest = local_dir / MPRA_FILE
    if dest.is_file():
        log(f"✅ {MPRA_FILE}: already downloaded at {dest}")
        return dest
    log(
        f"⬇️  {MPRA_FILE} is not pre-staged; downloading it once (about 3 MB):\n   {MPRA_URL}"
    )
    try:
        download_file(MPRA_URL, dest, log=log)
    except Exception as e:  # network, firewall, server down ...
        raise RuntimeError(
            f"Could not download {MPRA_FILE} ({e}).\n"
            f"Fix: download it by hand from the URL above (or from the 'data' folder of the GitHub repository "
            f"kircherlab/MPRA_SaturationMutagenesis) and put it in one of the PRESTAGED_DIRS or in {local_dir}, "
            f"then re-run this cell."
        ) from None
    log(f"✅ saved to {dest}")
    return dest


def load_mpra(path, release: str = "GRCh38") -> pd.DataFrame:
    """Read the processed MPRA table. One row per variant. Columns after loading:
    element, chrom, pos, ref, alt ('-' = 1-bp deletion), tags, dna, rna, effect (log2
    expression effect), p.
    """
    raw = pd.read_csv(path, sep="\t", low_memory=False)
    need = {
        "Chrom",
        "Pos",
        "Ref",
        "Alt",
        "Barcodes",
        "DNA",
        "RNA",
        "Coefficient",
        "pValue",
        "Element",
        "Release",
    }
    if not need.issubset(raw.columns):
        raise ValueError(
            f"{path}: expected columns {sorted(need)}, found {list(raw.columns)}"
        )
    raw = raw[raw["Release"] == release].copy()
    if raw.empty:
        raise ValueError(
            f"No rows for release {release!r}. Available: use 'GRCh38' or 'GRCh37'."
        )
    n_before = len(raw)
    raw = raw.dropna(
        subset=["Pos", "Ref", "Alt"]
    )  # a few rows in the source table have no coordinates
    n_dropped = n_before - len(raw)
    df = pd.DataFrame(
        {
            "element": raw["Element"].astype(str),
            "chrom": raw["Chrom"].astype(str),
            "pos": raw["Pos"].astype(int),
            "ref": raw["Ref"].astype(str),
            "alt": raw["Alt"].astype(str),
            "tags": raw["Barcodes"].astype(int),
            "dna": raw["DNA"].astype(int),
            "rna": raw["RNA"].astype(int),
            "effect": raw["Coefficient"].astype(float),
            "p": raw["pValue"].astype(float),
        }
    )
    df = df.reset_index(drop=True)
    df.attrs["n_dropped_no_coordinates"] = n_dropped
    return df


def element_reference(df_el: pd.DataFrame):
    """
    Rebuild an element's reference sequence from the table itself. Saturation
    mutagenesis hit (almost) every
    position, so the 'Ref' column spells out the sequence: no genome download needed.
    A position that has no variant at all becomes 'N'. Returns (sequence, genomic
    position of the first base).
    The function also checks that every row at a position agrees on the
    reference base."""
    by_pos = df_el.groupby("pos")["ref"].agg(lambda s: set(s))
    clashes = by_pos[by_pos.map(len) > 1]
    if len(clashes):
        raise ValueError(
            f"Inconsistent reference bases at positions {list(clashes.index[:5])}"
        )
    start, end = int(by_pos.index.min()), int(by_pos.index.max())
    seq = ["N"] * (end - start + 1)
    for p, s in by_pos.items():
        seq[p - start] = next(iter(s))
    out = "".join(seq)
    if set(out) - set("ACGTN"):
        raise ValueError(
            f"Unexpected characters in reconstructed sequence: {set(out) - set('ACGTN')}"
        )
    return out, start


def snv_table(
    df_el: pd.DataFrame, seq: str, start: int, min_tags: int = 1
) -> pd.DataFrame:
    """
    Single-nucleotide variants of one element, with 0-based index `idx` into `seq`
    (reference base re-checked).
    """
    d = df_el[
        (df_el["alt"].isin(list(BASES)))
        & (df_el["ref"].isin(list(BASES)))
        & (df_el["tags"] >= min_tags)
    ].copy()
    d["idx"] = d["pos"] - start
    bad = [(i, r) for i, r in zip(d["idx"], d["ref"]) if seq[i] != r]
    if bad:
        raise ValueError(
            f"Reference base mismatch for {len(bad)} variants, e.g. {bad[:3]}"
        )
    d["abs_effect"] = d["effect"].abs()
    return d.reset_index(drop=True)


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


# ======================================================================================
# 2. Models: load + score
# ======================================================================================
def resolve_device():
    import torch

    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _freeze(model, device):
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---- Nucleotide Transformer (masked LM over NON-overlapping 6-mers)
# ---------------------------------
_KMERS6 = [
    "".join(t) for t in itertools.product(BASES, repeat=6)
]  # index = base-4 number, A=0 C=1 G=2 T=3
_KMER_IDX = {k: i for i, k in enumerate(_KMERS6)}
_POW = 4 ** np.arange(5, -1, -1)  # place values of the 6 positions


def _alt_kmer_table() -> tuple[np.ndarray, np.ndarray]:
    """
    ALT[r, j, b] = index of the 6-mer you get by putting base b at position
    j of 6-mer r.
    """
    r = np.arange(4096)[:, None, None]
    b = np.arange(4)[None, None, :]
    ref_b = (r // _POW[None, :, None]) % 4
    return (r + (b - ref_b) * _POW[None, :, None]).astype(np.int64), ref_b


_ALT6, _REFB6 = _alt_kmer_table()


def load_nt(name: str, device):
    """Load a Nucleotide Transformer (v1) masked language model + tokenizer, freeze it,
    and work out which
    token ids are the 4096 possible 6-mers. Returns a dict (a 'bundle') used by
    `nt_snv_llr`.
    """
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = _freeze(AutoModelForMaskedLM.from_pretrained(name), device)
    vocab = tok.get_vocab()
    missing = [k for k in _KMERS6 if k not in vocab]
    if missing:
        raise ValueError(
            f"Tokenizer vocabulary lacks {len(missing)} of the 4096 6-mers (e.g. {missing[:3]}); "
            f"is {name} a 6-mer Nucleotide Transformer?"
        )
    kmer_ids = np.array([vocab[k] for k in _KMERS6])
    probe = (
        _KMERS6[0] + _KMERS6[1234] + _KMERS6[4095] + _KMERS6[77]
    )  # 24 bases = 4 tokens
    ids = list(tok(probe)["input_ids"])
    body = [vocab[probe[i : i + 6]] for i in range(0, 24, 6)]
    start = next((i for i in range(len(ids) - 3) if ids[i : i + 4] == body), None)
    if start is None:
        raise ValueError(
            "The tokenizer did not split a test sequence into the expected non-overlapping 6-mers "
            f"(got {tok.convert_ids_to_tokens(ids)})."
        )
    bundle = dict(
        kind="nt",
        name=name,
        tok=tok,
        model=model,
        device=device,
        kmer_ids=kmer_ids,
        prefix=ids[:start],
        suffix=ids[start + 4 :],
        mask_id=tok.mask_token_id,
        max_tokens=int(getattr(model.config, "max_position_embeddings", 1002)) - 2,
        n_params=sum(p.numel() for p in model.parameters()),
    )
    return bundle


def nt_snv_llr(
    bundle, seq: str, frames=(0, 3), batch_size: int = 32, progress=None
) -> np.ndarray:
    """
    Score EVERY possible single-nucleotide change in `seq` with a Nucleotide
    Transformer.

    How: the model reads non-overlapping 6-mers, so a SNV changes exactly one token. We
    hide that token with the
    <mask> token, read the model's probability over all 4096 possible 6-mers, and
    compare the 6-mer that carries
    the new base with the original 6-mer:   LLR = log p(new 6-mer) - log p(original
    6-mer).
    Where the cut points fall (the "frame") is arbitrary, so we repeat with several
    starting offsets and average.
    Returns (L, 4); NaN for the reference base itself and for bases never covered / next
    to an 'N'.
    """
    import torch

    L = len(seq)
    tot, cnt = np.zeros((L, 4)), np.zeros((L, 4))
    model, device = bundle["model"], bundle["device"]
    pre, suf, mask_id, kmer_ids = (
        bundle["prefix"],
        bundle["suffix"],
        bundle["mask_id"],
        bundle["kmer_ids"],
    )
    for f in frames:
        k = (L - f) // 6
        if k < 1:
            continue
        if k > bundle["max_tokens"]:
            raise ValueError(
                f"{L} bases need {k} tokens; this model reads at most {bundle['max_tokens']}."
            )
        kmers = [seq[f + 6 * i : f + 6 * i + 6] for i in range(k)]
        valid = [i for i, km in enumerate(kmers) if km in _KMER_IDX]
        ridx = np.array([_KMER_IDX.get(km, 0) for km in kmers])
        base = torch.tensor(pre + [int(kmer_ids[r]) for r in ridx] + suf)
        it = range(0, len(valid), batch_size)
        if progress is not None:
            it = progress(it)
        with torch.no_grad():
            for s in it:
                chunk = valid[s : s + batch_size]
                batch = base.unsqueeze(0).repeat(len(chunk), 1)
                cols = torch.tensor([len(pre) + t for t in chunk])
                batch[torch.arange(len(chunk)), cols] = mask_id
                bx = batch.to(device)
                logits = model(input_ids=bx, attention_mask=torch.ones_like(bx)).logits
                row = logits[torch.arange(len(chunk)), cols.to(device)].float()
                logp = (
                    torch.log_softmax(row, dim=-1)[
                        :, torch.as_tensor(kmer_ids, device=device)
                    ]
                    .cpu()
                    .numpy()
                )  # (B, 4096)
                for bi, t in enumerate(chunk):
                    r = ridx[t]
                    alt = _ALT6[r]  # (6, 4) indices of the mutated 6-mers
                    llr = logp[bi][alt] - logp[bi][r]  # (6, 4)
                    llr = np.where(_REFB6[r] == np.arange(4)[None, :], np.nan, llr)
                    block = slice(f + 6 * t, f + 6 * t + 6)
                    ok = ~np.isnan(llr)
                    tot[block] += np.where(ok, llr, 0.0)
                    cnt[block] += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / cnt, np.nan)


def nt_token_view(bundle, seq: str, idx: int, frame: int = 0, top_k: int = 5) -> dict:
    """Watch one blank being filled in. Mask the 6-mer token that contains base `idx`
    and report what the model expects
    there: the original 6-mer, its probability, the top-k guesses, and the probability
    of each of the 3 mutated 6-mers.
    """
    import torch

    t = (idx - frame) // 6
    k = (len(seq) - frame) // 6
    if not 0 <= t < k:
        raise ValueError("That base is not covered by the chosen frame.")
    kmers = [seq[frame + 6 * i : frame + 6 * i + 6] for i in range(k)]
    ids = torch.tensor(
        [
            bundle["prefix"]
            + [int(bundle["kmer_ids"][_KMER_IDX[km]]) for km in kmers]
            + bundle["suffix"]
        ]
    )
    col = len(bundle["prefix"]) + t
    ids[0, col] = bundle["mask_id"]
    with torch.no_grad():
        x = ids.to(bundle["device"])
        logits = (
            bundle["model"](input_ids=x, attention_mask=torch.ones_like(x))
            .logits[0, col]
            .float()
        )
    p = (
        torch.softmax(logits, dim=-1)[
            torch.as_tensor(bundle["kmer_ids"], device=bundle["device"])
        ]
        .cpu()
        .numpy()
    )
    p = p / p.sum()  # renormalize over the 4096 real 6-mers
    ref = kmers[t]
    j = idx - (frame + 6 * t)
    alts = {b: ref[:j] + b + ref[j + 1 :] for b in BASES if b != ref[j]}
    top = np.argsort(-p)[:top_k]
    return dict(
        ref_kmer=ref,
        offset_in_kmer=j,
        p_ref=float(p[_KMER_IDX[ref]]),
        top=[(_KMERS6[i], float(p[i])) for i in top],
        alts={b: (km, float(p[_KMER_IDX[km]])) for b, km in alts.items()},
    )


# ---- HyenaDNA (causal LM over single nucleotides)
# ------------------------------------------------------
import contextlib


@contextlib.contextmanager
def _torch_jit_compat():
    """HyenaDNA's downloaded code decorates a helper with `@torch.jit.script` at import
    time. Recent PyTorch releases no longer provide `torch.jit.script`, so importing the
    model fails with "module 'torch.jit' has no attribute 'script'". That decorator
    is only a speed-up, so while the model code is imported we substitute one that
    returns the function unchanged. If `torch.jit.script` exists, nothing is touched.
    The original state is restored afterwards, so other libraries are unaffected."""
    import torch

    jit = getattr(torch, "jit", None)
    if jit is None or hasattr(jit, "script"):
        yield
        return

    def _passthrough(obj=None, *args, **kwargs):
        return obj if obj is not None else (lambda f: f)

    jit.script = _passthrough
    try:
        yield
    finally:
        try:
            del jit.script
        except AttributeError:
            pass


def load_hyena(name: str, device):
    """Load a HyenaDNA causal language model (needs trust_remote_code: the
    architecture's code is downloaded with
    the weights). Returns a bundle for `hyena_snv_llr`. Raises if the
    checkpoint has no language-model head.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with _torch_jit_compat():
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        model = _freeze(
            AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True), device
        )
    ids = tok("ACGT", add_special_tokens=False)["input_ids"]
    if len(ids) != 4:
        raise ValueError(
            f"Expected one token per nucleotide, got {len(ids)} tokens for 'ACGT'."
        )
    base_ids = [tok.convert_tokens_to_ids(b) for b in BASES]
    if base_ids != list(ids):
        base_ids = list(ids)
    return dict(
        kind="hyena",
        name=name,
        tok=tok,
        model=model,
        device=device,
        base_ids=base_ids,
        n_params=sum(p.numel() for p in model.parameters()),
    )


def _seq_logliks(bundle, ids: "np.ndarray", batch_size: int) -> np.ndarray:
    """
    Sum of log p(next base | bases so far) over the whole sequence, for each row of
    `ids` (N, T).
    """
    import torch

    model, device = bundle["model"], bundle["device"]
    out = np.empty(len(ids))
    with torch.no_grad():
        for s in range(0, len(ids), batch_size):
            x = torch.as_tensor(ids[s : s + batch_size]).to(device)
            logits = model(input_ids=x).logits.float()
            lp = torch.log_softmax(logits[:, :-1], dim=-1)
            ll = lp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1).sum(dim=1)
            out[s : s + len(x)] = ll.cpu().numpy()
    return out


def hyena_snv_llr(bundle, seq: str, batch_size: int = 32, progress=None) -> np.ndarray:
    """
    Score every single-nucleotide change with a causal model: LLR = log P(sequence with
    the change) - log P(reference
    sequence), where log P is the sum of next-base log-probabilities along
    the whole element.
    Returns (L, 4); NaN for the reference base itself and for positions that
    are 'N'."""
    L = len(seq)
    ref_ids = np.array(bundle["tok"](seq, add_special_tokens=False)["input_ids"])
    if len(ref_ids) != L:
        raise ValueError("Tokenizer did not give one token per base.")
    out = np.full((L, 4), np.nan)
    todo = [
        (p, b)
        for p in range(L)
        if seq[p] in BASE_INDEX
        for b in range(4)
        if b != BASE_INDEX[seq[p]]
    ]
    ref_ll = _seq_logliks(bundle, ref_ids[None, :], 1)[0]
    chunk = batch_size * 8
    it = range(0, len(todo), chunk)
    if progress is not None:
        it = progress(it)
    for s in it:
        part = todo[s : s + chunk]
        ids = np.repeat(ref_ids[None, :], len(part), axis=0)
        for r, (p, b) in enumerate(part):
            ids[r, p] = bundle["base_ids"][b]
        ll = _seq_logliks(bundle, ids, batch_size)
        for (p, b), v in zip(part, ll):
            out[p, b] = v - ref_ll
    return out


# ---- both strands
# -----------------------------------------------------------------------------------
def to_forward_coordinates(mat_rc: np.ndarray) -> np.ndarray:
    """A score matrix computed on the reverse-complement sequence -> same variants
    described on the forward strand.
    (Row i of the reverse complement is forward position L-1-i; base b there is the
    complement of base 3-b.)
    """
    return mat_rc[::-1, ::-1].copy()


def score_both_strands(score_fn, seq: str) -> dict:
    """Run `score_fn(sequence) -> (L,4)` on the forward sequence and on its
    reverse complement.
    DNA models are not guaranteed to treat the two strands alike, and which strand is
    'the' gene strand differs
    between elements, so we look at both and average. Returns {'plus': ..., 'minus':
    ..., 'mean': ...} in forward coordinates.
    """
    plus = score_fn(seq)
    minus = to_forward_coordinates(score_fn(revcomp(seq)))
    both = np.stack([plus, minus])
    n = np.isfinite(both).sum(axis=0)
    mean = np.where(
        n > 0, np.nansum(both, axis=0) / np.maximum(n, 1), np.nan
    )  # NaN only where neither strand has a score
    return {"plus": plus, "minus": minus, "mean": mean}


def cache_get(
    results_dir, model_name: str, element: str, seq: str, tag: str, compute_fn
):
    """
    Load cached scores for (model, element, sequence, settings), or compute
    and save them.
    """
    h = hashlib.sha256((seq + tag).encode()).hexdigest()[:10]
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{model_name}__{element}__{h}")
    d = Path(results_dir) / "dna_cache"
    d.mkdir(parents=True, exist_ok=True)
    path = d / (safe + ".npz")
    if path.is_file():
        z = np.load(path)
        return {k: z[k] for k in z.files}, True
    res = compute_fn()
    np.savez(path, **{k: v for k, v in res.items()})
    return res, False


def variant_scores(df: pd.DataFrame, mat: np.ndarray) -> np.ndarray:
    """
    Pick, for each variant row (columns idx and alt), its LLR from an (L, 4)
    matrix."""
    alt = df["alt"].map(BASE_INDEX).to_numpy()
    return mat[df["idx"].to_numpy(), alt]


# ======================================================================================
# 3. Baselines that use no AI at all
# ======================================================================================
_TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}


def baseline_features(df: pd.DataFrame, seq: str) -> pd.DataFrame:
    """
    Cheap, model-free guesses for 'how disruptive is this variant?'. Higher
    = predicted more disruptive.
      transversion : 1 if purine<->pyrimidine, 0 for a transition (transitions are the
      common, milder changes)
      gc_change    : 1 if the change swaps G/C for A/T or back (alters local GC content)
      cpg          : 1 if the reference base is part of a CpG dinucleotide (a
      hypermutable, often functional spot)
      centrality   : distance from the nearer edge of the element (variants at the very
      edge matter less)
    """
    L = len(seq)
    ref, alt, idx = df["ref"].to_numpy(), df["alt"].to_numpy(), df["idx"].to_numpy()
    transv = np.array([0 if (r, a) in _TRANSITIONS else 1 for r, a in zip(ref, alt)])
    gc = np.array([int((r in "GC") != (a in "GC")) for r, a in zip(ref, alt)])
    cpg = np.array(
        [
            int(
                (r == "C" and i + 1 < L and seq[i + 1] == "G")
                or (r == "G" and i > 0 and seq[i - 1] == "C")
            )
            for r, i in zip(ref, idx)
        ]
    )
    cent = np.minimum(idx, L - 1 - idx)
    return pd.DataFrame(
        {"transversion": transv, "gc_change": gc, "cpg": cpg, "centrality": cent},
        index=df.index,
    )


def position_profile(df: pd.DataFrame, col: str, length: int) -> np.ndarray:
    """
    Average of `col` over the (up to 3) variants at each position -> array of length
    `length` (NaN if none).
    """
    s = df.groupby("idx")[col].mean()
    out = np.full(length, np.nan)
    out[s.index.to_numpy()] = s.to_numpy()
    return out


# ======================================================================================
# 4. Statistics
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
    ok = np.isfinite(score)
    y_true, score = y_true[ok], score[ok]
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


def shuffle_null_spearman(x, y, n_perm=1000, seed=0):
    """
    What does a *useless* score achieve? Spearman between y and randomly shuffled x:
    returns (2.5%, 97.5%) range.
    """
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    vals = [spearman(rng.permutation(x), y) for _ in range(n_perm)]
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


# ======================================================================================
# 5. Labeled DNA classification tasks (GenomicBenchmarks, Gresova et al. 2023, BMC
# Genomic Data 24:25)
# ======================================================================================
GB_TASKS = {
    "human_nontata_promoters": "human promoters (non-TATA) vs. sequences that are not promoters; 251 bp",
    "human_enhancers_cohn": "human enhancers (Cohn et al. 2018) vs. matched negatives; ~500 bp",
}
GB_HF_REPO = "katarinagresova/Genomic_Benchmarks_{name}"  # Hugging Face dataset id


def _read_table(path: Path) -> pd.DataFrame:
    p = str(path)
    if p.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if p.endswith((".tsv", ".tsv.gz")) else ",")


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    """
    Find the DNA column and the label column whatever they are called -> columns 'seq'
    (upper-case ACGTN) and 'label' (0/1).
    """
    seq_col = None
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("str"):
            sample = "".join(df[c].astype(str).head(20)).upper()
            if sample and set(sample) <= set("ACGTN"):
                seq_col = c
                break
    if seq_col is None:
        raise ValueError(f"No DNA column found in columns {list(df.columns)}")
    lab_candidates = [
        c for c in df.columns if c != seq_col and pd.api.types.is_integer_dtype(df[c])
    ]
    pref = [c for c in lab_candidates if c.lower() in ("label", "labels", "y", "class")]
    lab_col = (pref or lab_candidates or [None])[0]
    if lab_col is None:
        raise ValueError(f"No integer label column found in columns {list(df.columns)}")
    out = pd.DataFrame(
        {"seq": df[seq_col].astype(str).str.upper(), "label": df[lab_col].astype(int)}
    )
    return out.reset_index(drop=True)


def _find_task_files(name: str, base: Path):
    """
    (train_path, test_path) if both splits are found under `base`; the two
    may use different formats.
    """
    for sub in ("", "genomic_benchmarks", "dna", "mpra"):
        root = base / sub if sub else base
        found = {}
        for split in ("train", "test"):
            for ext in (".parquet", ".csv", ".tsv"):
                for p in (root / f"{name}_{split}{ext}", root / name / f"{split}{ext}"):
                    if p.is_file() and split not in found:
                        found[split] = p
        if len(found) == 2:
            return found["train"], found["test"]
    return None


def locate_or_download_task(name: str, search_dirs, local_dir, log=print):
    """
    Return (train_df, test_df), each with columns seq, label.
    Order: 1) pre-staged folder holding `<name>_train/_test` (.parquet/.csv/.tsv, or
    `<name>/train.*`, `<name>/test.*`)
           2) the local data folder from an earlier run  3) download from the Hugging
              Face hub (needs `datasets`).
    """
    local_dir = Path(local_dir)
    for base in clean_dirs(search_dirs):
        if base.is_dir():
            f = _find_task_files(name, base)
            if f:
                log(f"✅ {name}: pre-staged copy in {f[0].parent}")
                return _standardise(_read_table(f[0])), _standardise(_read_table(f[1]))
    f = _find_task_files(name, local_dir)
    if f:
        log(f"✅ {name}: already downloaded in {local_dir}")
        return _standardise(_read_table(f[0])), _standardise(_read_table(f[1]))
    repo = GB_HF_REPO.format(name=name)
    log(
        f"⬇️  {name} is not pre-staged; downloading it from the Hugging Face hub ({repo})."
    )
    try:
        from datasets import load_dataset

        ds = load_dataset(repo)
        tr, te = _standardise(ds["train"].to_pandas()), _standardise(
            ds["test"].to_pandas()
        )
    except Exception as e:
        raise RuntimeError(
            f"Could not get {name} ({type(e).__name__}: {str(e)[:200]}).\n"
            f"Fix: obtain the dataset by hand (Python package `genomic-benchmarks`, or the hub dataset {repo}), save the "
            f"two splits as `{name}_train.csv` and `{name}_test.csv` (columns: seq,label) in one of the PRESTAGED_DIRS "
            f"or in {local_dir}, and re-run this cell."
        ) from None
    local_dir.mkdir(parents=True, exist_ok=True)
    tr.to_csv(local_dir / f"{name}_train.csv", index=False)
    te.to_csv(local_dir / f"{name}_test.csv", index=False)
    log(f"✅ saved to {local_dir}")
    return tr, te


def stratified_subsample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """n rows, keeping the class proportions (all rows if n >= len(df))."""
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    parts = [
        g.sample(max(1, round(n * len(g) / len(df))), random_state=seed)
        for _, g in df.groupby("label")
    ]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ======================================================================================
# 6. Frozen embeddings
# ======================================================================================
import contextlib as _contextlib


@_contextlib.contextmanager
def _tf_compat():
    """
    Let older remote-code models (NT v2, DNABERT-2, ...) import on transformers 5.x.
    transformers 5 dropped a few helpers that their custom modeling files import;
    put them back while the model is being loaded, then remove them again.
    """
    import torch
    from transformers import pytorch_utils as pu

    added = []
    if not hasattr(pu, "find_pruneable_heads_and_indices"):

        def find_pruneable_heads_and_indices(
            heads, n_heads, head_size, already_pruned_heads
        ):
            mask = torch.ones(n_heads, head_size)
            heads = set(heads) - already_pruned_heads
            for head in heads:
                head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
                mask[head] = 0
            mask = mask.view(-1).contiguous().eq(1)
            return heads, torch.arange(len(mask))[mask].long()

        pu.find_pruneable_heads_and_indices = find_pruneable_heads_and_indices
        added.append("find_pruneable_heads_and_indices")
    # Remote models written for transformers 4 never call post_init(), so the attribute
    # that transformers 5 sets there (all_tied_weights_keys) is missing when it loads
    # weights. Provide it on demand while loading, stored on the instance.
    from transformers import PreTrainedModel

    patched_pm = False
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):

        def _atk_get(self):
            val = self.__dict__.get("all_tied_weights_keys")
            if val is None:
                try:
                    val = self.get_expanded_tied_weights_keys(all_submodels=False)
                except Exception:  # noqa: BLE001
                    val = {}
                self.__dict__["all_tied_weights_keys"] = val
            return val

        def _atk_set(self, val):
            self.__dict__["all_tied_weights_keys"] = val

        PreTrainedModel.all_tied_weights_keys = property(_atk_get, _atk_set)
        patched_pm = True
    try:
        yield
    finally:
        for n in added:
            if hasattr(pu, n):
                delattr(pu, n)
        if patched_pm:
            del PreTrainedModel.all_tied_weights_keys


def _patch_legacy_pretrained(model):
    """
    transformers 5 removed a few PreTrainedModel helper methods that remote-code models
    written for transformers 4 call inside forward() (NT v2 uses get_extended_attention_mask
    and get_head_mask). Put encoder-only versions back on the loaded model's classes.
    """
    import torch
    from transformers import PreTrainedModel

    def get_extended_attention_mask(self, attention_mask, input_shape=None, device=None, dtype=None):
        if dtype is None:
            dtype = self.dtype
        if attention_mask.dim() == 3:
            ext = attention_mask[:, None, :, :]
        elif attention_mask.dim() == 2:
            ext = attention_mask[:, None, None, :]
        else:
            raise ValueError(f"Bad attention_mask shape {tuple(attention_mask.shape)}")
        ext = ext.to(dtype=dtype)
        return (1.0 - ext) * torch.finfo(dtype).min

    def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
        if head_mask is None:
            return [None] * num_hidden_layers
        if head_mask.dim() == 1:
            head_mask = head_mask[None, None, :, None, None].expand(num_hidden_layers, -1, -1, -1, -1)
        elif head_mask.dim() == 2:
            head_mask = head_mask[:, None, :, None, None]
        head_mask = head_mask.to(dtype=self.dtype)
        return head_mask

    for m in model.modules():
        if isinstance(m, PreTrainedModel):
            cls = type(m)
            if not hasattr(cls, "get_extended_attention_mask"):
                cls.get_extended_attention_mask = get_extended_attention_mask
            if not hasattr(cls, "get_head_mask"):
                cls.get_head_mask = get_head_mask
    return model


@contextlib.contextmanager
def _no_meta_init():
    """
    transformers 5 builds every model on the "meta" device and fills in the weights later.
    DNABERT-2's remote code builds its ALiBi bias inside __init__ from a mix of tensors
    (torch.arange follows the meta device, torch.Tensor(list) stays on the CPU), which
    fails with "Tensor on device meta is not on the expected device cpu!". While this
    context is active the model is built on the CPU instead (117M parameters: fast, and
    the real ALiBi values are computed correctly). Older transformers: no change.
    """
    import torch
    from transformers import PreTrainedModel

    orig = PreTrainedModel.__dict__.get("get_init_context")
    if orig is None or not hasattr(orig, "__func__"):
        yield
        return
    fn = orig.__func__

    def patched(cls, *args, **kwargs):
        ctxs = fn(cls, *args, **kwargs)
        return [c for c in ctxs if not (isinstance(c, torch.device) and c.type == "meta")]

    PreTrainedModel.get_init_context = classmethod(patched)
    try:
        yield
    finally:
        PreTrainedModel.get_init_context = orig


def load_encoder(kind: str, name: str, device):
    """
    Load a DNA language model as a *feature extractor* (no language-modeling head
    needed).
      kind = 'nt'        Nucleotide Transformer v1 (non-overlapping 6-mers)
      kind = 'agront'    AgroNT, the plant-genome Nucleotide Transformer (6-mers, 1B
      parameters; read through the
                         masked-LM class so that every layer's hidden states are
                         available)
      kind = 'ntv2'      Nucleotide Transformer v2 (6-mers; custom code,
      trust_remote_code; includes the multi-species models)
      kind = 'dnabert2'  DNABERT-2 (byte-pair encoding; custom code, trust_remote_code)
      kind = 'hyena'     HyenaDNA (one token per base; custom code, trust_remote_code)
    """
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    if kind in ("agront", "ntv2"):
        # AgroNT's card loads it without remote code; NT v2 needs it. Try the safe way
        # first, then the other.
        orders = (False, True) if kind == "agront" else (True,)
        last_err = None
        for remote in orders:
            try:
                with _tf_compat():
                    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=remote)
                    kw = {}
                    if remote:
                        # transformers 5 no longer gives every config the old BERT-style
                        # defaults that NT v2's remote code reads (config.is_decoder, ...).
                        from transformers import AutoConfig

                        cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
                        for attr, default in (
                            ("is_decoder", False),
                            ("add_cross_attention", False),
                            ("is_encoder_decoder", False),
                            ("use_cache", False),
                            ("output_attentions", False),
                            ("output_hidden_states", False),
                            ("chunk_size_feed_forward", 0),
                        ):
                            if not hasattr(cfg, attr):
                                setattr(cfg, attr, default)
                        kw["config"] = cfg
                    model = AutoModelForMaskedLM.from_pretrained(
                        name, trust_remote_code=remote, **kw
                    )
                    if remote:
                        _patch_legacy_pretrained(model)
                    model = _freeze(model, device)
                break
            except (
                Exception
            ) as e:  # noqa: BLE001 - try the next way, report the last error
                last_err = e
        else:
            raise last_err
        return dict(
            kind=kind,
            name=name,
            tok=tok,
            model=model,
            device=device,
            n_params=sum(p.numel() for p in model.parameters()),
            supports_layers=True,
        )
    remote = kind in ("dnabert2", "hyena")
    no_meta = _no_meta_init() if kind == "dnabert2" else contextlib.nullcontext()
    with _torch_jit_compat(), _tf_compat(), no_meta:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=remote)
        kw = {}
        if kind == "dnabert2":
            # transformers > 4.28: the remote BertConfig must be the stock one, or
            # AutoModel raises "config_class ... not consistent".
            from transformers.models.bert.configuration_bert import BertConfig

            kw["config"] = BertConfig.from_pretrained(name)
        model = AutoModel.from_pretrained(name, trust_remote_code=remote, **kw)
        if kind == "dnabert2":
            # DNABERT-2's remote code uses a Triton flash-attention kernel whenever Triton
            # imports, and that kernel is written for an old Triton ("dot() got an
            # unexpected keyword argument 'trans_b'"). The code falls back to ordinary
            # PyTorch attention when flash_attn_qkvpacked_func is None, so switch it off.
            import sys

            for mod_name in {type(m).__module__ for m in model.modules()}:
                mod = sys.modules.get(mod_name)
                if mod is not None and hasattr(mod, "flash_attn_qkvpacked_func"):
                    mod.flash_attn_qkvpacked_func = None
        model = _freeze(model, device)
    return dict(
        kind=kind,
        name=name,
        tok=tok,
        model=model,
        device=device,
        n_params=sum(p.numel() for p in model.parameters()),
        supports_layers=(kind == "nt"),
    )


def _tokenize_batch(bundle, seqs, max_len=None):
    tok = bundle["tok"]
    kw = dict(return_tensors="pt", padding=True, truncation=True)
    if max_len:
        kw["max_length"] = max_len
    enc = tok(list(seqs), **kw)
    return enc


def embed_sequences(
    bundle, seqs, layers=(-1,), batch_size: int = 32, max_tokens=None, progress=None
) -> dict:
    """
    Mean-pooled embeddings (one vector per sequence) from the requested layers (-1 =
    last; negative or 0..n).
    Padding and special tokens are excluded from the average. Returns {layer: array (N,
    hidden)}.
    DNABERT-2 and HyenaDNA are read from their last layer only; asking for
    others raises.
    """
    import torch

    model, device = bundle["model"], bundle["device"]
    if not bundle["supports_layers"] and any(layer != -1 for layer in layers):
        raise ValueError(
            f"{bundle['name']} is read from its last layer only; use layers=(-1,)."
        )
    out = {layer: [] for layer in layers}
    it = range(0, len(seqs), batch_size)
    if progress is not None:
        it = progress(it)
    tok = bundle["tok"]
    special = set(getattr(tok, "all_special_ids", []) or [])
    with torch.no_grad():
        for s in it:
            enc = _tokenize_batch(bundle, seqs[s : s + batch_size], max_tokens)
            ids = enc["input_ids"].to(device)
            if "attention_mask" in enc:
                att = enc["attention_mask"].to(device)
            else:  # some custom tokenizers (HyenaDNA) return no mask: derive it from the pad id
                pad = getattr(tok, "pad_token_id", None)
                att = (ids != pad).long() if pad is not None else torch.ones_like(ids)
            keep = att.clone()
            for sid in special:
                keep = keep * (ids != sid)
            kw = (
                {} if bundle["kind"] == "hyena" else {"attention_mask": att}
            )  # HyenaDNA's forward takes no mask
            if bundle["supports_layers"]:
                hs = model(input_ids=ids, output_hidden_states=True, **kw).hidden_states
            else:
                hs = None
                last = model(input_ids=ids, **kw)[0]
            w = keep.unsqueeze(-1).float()
            denom = w.sum(dim=1).clamp(min=1.0)
            for layer in layers:
                h = hs[layer] if hs is not None else last
                out[layer].append(((h.float() * w).sum(dim=1) / denom).cpu().numpy())
    return {layer: np.concatenate(v) for layer, v in out.items()}


# ======================================================================================
# 7. Probes, baselines and metrics for classification
# ======================================================================================
def kmer_features(seqs, k: int = 4):
    """
    Normalized k-mer frequency vectors (the classic no-neural-network DNA
    baseline)."""
    from sklearn.feature_extraction.text import CountVectorizer

    vec = CountVectorizer(analyzer="char", ngram_range=(k, k), lowercase=False)
    return vec


def fit_probe(Xtr, ytr, Xval, yval, Cs=(0.01, 0.1, 1.0, 10.0), seed: int = 0):
    """
    Standardize features, then a logistic regression whose strength C is
    chosen on the validation split.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    best, best_auc = None, -1.0
    for C in Cs:
        # scikit-learn 1.10 renamed C to alpha (alpha = 1 / C); older versions only know C.
        if "alpha" in LogisticRegression().get_params():
            lr = LogisticRegression(alpha=1.0 / C, max_iter=2000, random_state=seed)
        else:
            lr = LogisticRegression(C=C, max_iter=2000, random_state=seed)
        m = make_pipeline(StandardScaler(), lr)
        m.fit(Xtr, ytr)
        auc = roc_auc_score(yval, m.predict_proba(Xval)[:, 1])
        if auc > best_auc:
            best, best_auc = (m, C), auc
    return best[0], best[1], best_auc


def classification_metrics(y, p) -> dict:
    """
    Accuracy, Matthews correlation coefficient and ROC AUC from true labels y and
    P(class 1).
    """
    from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score

    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    pred = (p >= 0.5).astype(int)
    return dict(
        accuracy=float(accuracy_score(y, pred)),
        mcc=float(matthews_corrcoef(y, pred)),
        auc=float(roc_auc_score(y, p)),
    )


def metrics_ci(y, p, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """
    The same metrics with percentile-bootstrap confidence intervals (resampling test
    sequences).
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    base = classification_metrics(y, p)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in base}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        m = classification_metrics(y[i], p[i])
        for k in base:
            boots[k].append(m[k])
    out = {}
    for k, v in base.items():
        lo, hi = np.percentile(boots[k], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out[k] = (v, float(lo), float(hi))
    return out


def paired_auc_difference(
    y, p_a, p_b, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
):
    """
    AUC(a) - AUC(b) on the SAME test sequences, with a bootstrap CI. If the CI excludes
    0, the models really differ.
    """
    from sklearn.metrics import roc_auc_score

    y, p_a, p_b = (
        np.asarray(y).astype(int),
        np.asarray(p_a, float),
        np.asarray(p_b, float),
    )
    d0 = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d0), float(lo), float(hi)


# ======================================================================================
# 8. LoRA, written out in full (so there is nothing hidden) + a small fine-tuning loop
# ======================================================================================
def _make_lora_class():
    import torch.nn as nn

    class _LoRALinear(nn.Module):
        """
        y = W x + (alpha/r) * B(A(x)): the original weight W stays frozen; only the tiny
        matrices A and B learn.
        """

        def __init__(
            self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.1
        ):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.A = nn.Linear(base.in_features, r, bias=False)
            self.B = nn.Linear(r, base.out_features, bias=False)
            nn.init.kaiming_uniform_(self.A.weight, a=5**0.5)
            nn.init.zeros_(
                self.B.weight
            )  # starts as an exact copy of the pre-trained model
            self.scale = alpha / r
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            return self.base(x) + self.B(self.A(self.drop(x))) * self.scale

    return _LoRALinear


def add_lora(
    model,
    target_names=("query", "value"),
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.1,
) -> int:
    """
    Wrap every nn.Linear whose attribute name is in `target_names` with LoRA. Returns
    how many were wrapped.
    """
    import torch.nn as nn

    cls = _make_lora_class()
    n = 0
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                setattr(
                    module, child_name, cls(child, r=r, alpha=alpha, dropout=dropout)
                )
                n += 1
    if n == 0:
        raise ValueError(
            f"No Linear layers named {target_names} found; this architecture uses other names."
        )
    return n


def count_trainable(model) -> tuple:
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tr, tot


def _make_classifier_class():
    import contextlib
    import torch
    import torch.nn as nn

    class _SeqClassifier(nn.Module):
        """Encoder -> mean pooling over real tokens -> linear layer -> 2 classes."""

        def __init__(self, encoder, hidden: int, n_classes: int = 2):
            super().__init__()
            self.encoder = encoder
            self.head = nn.Linear(hidden, n_classes)
            # True when no encoder weight learns: the encoder then runs without building
            # a graph, so no activations are stored for backpropagation.
            self.encoder_frozen = False
            # torch.bfloat16 to run the encoder in mixed precision (None = full precision)
            self.amp_dtype = None

        def features(self, input_ids, attention_mask, keep=None):
            amp = (
                torch.autocast("cuda", dtype=self.amp_dtype)
                if self.amp_dtype is not None
                else contextlib.nullcontext()
            )
            grad = torch.no_grad() if self.encoder_frozen else contextlib.nullcontext()
            with grad, amp:
                h = self.encoder(
                    input_ids=input_ids, attention_mask=attention_mask
                ).last_hidden_state
            h = h.float()  # pooling and the head always run in full precision
            w = (attention_mask if keep is None else keep).unsqueeze(-1).to(h.dtype)
            return (h * w).sum(1) / w.sum(1).clamp(min=1.0)

        def forward(self, input_ids, attention_mask, keep=None):
            return self.head(self.features(input_ids, attention_mask, keep))

    return _SeqClassifier


def finetune_classifier(
    bundle,
    train_df,
    val_df,
    test_df,
    mode: str = "lora",
    epochs: int = 3,
    lr: float = 1e-4,
    batch_size: int = 16,
    r: int = 8,
    alpha: int = 16,
    seed: int = 0,
    max_tokens=None,
    patience: int = 2,
    log=print,
    grad_checkpoint: bool = False,
    amp: bool = True,
    feature_cache=None,
):
    """
    Fine-tune a copy of the encoder in `bundle` on (seq,label) rows.  mode='lora': only
    LoRA matrices + head learn;
    mode='head': only the head learns on top of the frozen encoder, with the same
    training loop (a fair control).
    Early stopping on validation AUC. Returns dict(test_prob=..., val_auc=...,
    trainable=..., total=..., epochs_run=...).

    Speed and memory:
      * mode='head': the encoder is frozen, so every sequence's pooled embedding is
        computed ONCE (no gradients) and the head trains on those vectors: the same
        optimizer, batches and epochs as before, without re-running the 500M-parameter
        encoder every epoch. Pass one `feature_cache` dict to several calls to share the
        vectors between them (it maps sequence -> embedding).
      * amp=True: on a GPU with bfloat16, the encoder runs in mixed precision (the
        pooling, head and loss stay in float32), and float32 matrix multiplications may
        use TensorFloat-32. Several times faster than full precision; the AUCs change
        only in the third decimal.
      * grad_checkpoint (LoRA): False stores every layer's activations (about 7 GB for
        the 500M Nucleotide Transformer at batch size 16). Set True to recompute them
        during the backward pass instead: about 25% slower, much less GPU memory, for
        a GPU that runs out of memory.
    """
    import copy
    import gc
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score

    if bundle["kind"] != "nt":
        raise ValueError(
            "finetune_classifier is written for the Nucleotide Transformer (query/value attention layers)."
        )
    device = bundle["device"]
    on_gpu = getattr(device, "type", str(device)) == "cuda"
    amp_dtype, prev_precision = None, None
    if on_gpu:
        # free whatever an earlier arm or cell left behind, and measure this run's peak
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        prev_precision = torch.get_float32_matmul_precision()
        if amp:
            torch.set_float32_matmul_precision("high")
            if torch.cuda.is_bf16_supported():
                amp_dtype = torch.bfloat16
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    try:
        if mode == "lora":
            enc = copy.deepcopy(bundle["model"]).to(device)
            for p in enc.parameters():
                p.requires_grad_(False)
            add_lora(enc, r=r, alpha=alpha)
            enc.to(device)
        else:
            enc = bundle["model"]  # frozen, evaluated and never modified: no copy needed
        hidden = int(enc.config.hidden_size)
        model = _make_classifier_class()(enc, hidden).to(device)
        model.encoder_frozen = mode != "lora"
        model.amp_dtype = amp_dtype
        if mode == "lora" and grad_checkpoint:
            try:
                enc.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except Exception:  # noqa: BLE001 - an encoder without support just uses more memory
                pass
        params = [p for p in model.parameters() if p.requires_grad]
        trainable, total = count_trainable(model)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        train_names = {n for n, p in model.named_parameters() if p.requires_grad}
        tok = bundle["tok"]
        special = set(getattr(tok, "all_special_ids", []) or [])
        cache = feature_cache if feature_cache is not None else {}

        def tokenize(seqs):
            enc_ = _tokenize_batch(bundle, seqs, max_tokens)
            ids, att = enc_["input_ids"].to(device), enc_["attention_mask"].to(device)
            keep = att.clone()
            for sid in special:
                keep = keep * (ids != sid)
            return ids, att, keep

        def feats(df):
            """Pooled embeddings of df's sequences from the frozen encoder (cached)."""
            seqs = df["seq"].tolist()
            todo = list(dict.fromkeys(s for s in seqs if s not in cache))
            step = max(32, 2 * batch_size)
            for s in range(0, len(todo), step):
                part = todo[s : s + step]
                with torch.no_grad():
                    f = model.features(*tokenize(part)).cpu().numpy()
                for q, v in zip(part, f):
                    cache[q] = v
            return torch.from_numpy(np.stack([cache[q] for q in seqs])).to(device)

        def batches(df, shuffle):
            idx = rng.permutation(len(df)) if shuffle else np.arange(len(df))
            y_all = torch.tensor(df["label"].to_numpy()).to(device)
            if mode == "head":
                F = feats(df)
                for s in range(0, len(df), batch_size):
                    sel = torch.as_tensor(idx[s : s + batch_size], device=device)
                    yield (F[sel],), y_all[sel]
            else:
                for s in range(0, len(df), batch_size):
                    part = df.iloc[idx[s : s + batch_size]]
                    yield tokenize(part["seq"].tolist()), torch.tensor(
                        part["label"].to_numpy()
                    ).to(device)

        def logits_of(inp):
            return model.head(inp[0]) if mode == "head" else model(*inp)

        def predict(df):
            if mode == "lora":
                model.eval()
            out = []
            with torch.no_grad():
                for inp, _ in batches(df, False):
                    out.append(
                        torch.softmax(logits_of(inp).float(), -1)[:, 1].cpu().numpy()
                    )
            return np.concatenate(out)

        best_auc, best_state, bad, ran = -1.0, None, 0, 0
        for ep in range(epochs):
            if mode == "lora":
                model.train()
            losses = []
            for inp, y in batches(train_df, True):
                loss = nn.functional.cross_entropy(logits_of(inp).float(), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            ran += 1
            vauc = roc_auc_score(val_df["label"], predict(val_df))
            log(
                f"   epoch {ep + 1}/{epochs}: train loss {np.mean(losses):.3f} | validation AUC {vauc:.3f}"
            )
            if vauc > best_auc:
                best_auc, bad = vauc, 0
                best_state = {
                    k: v.detach().clone()
                    for k, v in model.state_dict().items()
                    if k in train_names
                }
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state, strict=False)
        res = dict(
            test_prob=predict(test_df),
            val_auc=float(best_auc),
            trainable=trainable,
            total=total,
            epochs_run=ran,
        )
        del model, enc, opt, params, best_state
        if on_gpu:
            res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
            log(f"   peak GPU memory {res['peak_gpu_gb']:.1f} GB")
            gc.collect()
            torch.cuda.empty_cache()
        return res
    finally:
        if prev_precision is not None:
            torch.set_float32_matmul_precision(prev_precision)


def embed_cached(
    results_dir,
    label: str,
    bundle,
    seqs,
    layers=(-1,),
    max_tokens=None,
    batch_size: int = 32,
    progress=None,
):
    """
    `embed_sequences` with an on-disk cache keyed by (model label, layers, the exact
    sequences).
    """
    seqs = list(seqs)
    h = hashlib.sha256(
        ("\n".join(seqs) + f"|{layers}|{max_tokens}").encode()
    ).hexdigest()[:12]
    d = Path(results_dir) / "dna_cache"
    d.mkdir(parents=True, exist_ok=True)
    path = d / (
        re.sub(r"[^A-Za-z0-9._-]+", "_", f"emb__{label}__{len(seqs)}__{h}") + ".npz"
    )
    if path.is_file():
        z = np.load(path)
        return {int(k[1:].replace("m", "-")): z[k] for k in z.files}, True
    out = embed_sequences(
        bundle,
        seqs,
        layers=layers,
        batch_size=batch_size,
        max_tokens=max_tokens,
        progress=progress,
    )
    np.savez(
        path, **{f"L{str(layer).replace('-', 'm')}": v for layer, v in out.items()}
    )
    return out, False


def kmer_probe_scores(
    train_seqs, ytr, val_seqs, yval, test_seqs, ks=(3, 4, 5, 6), seed: int = 0
):
    """The no-neural-network baseline: k-mer frequency vectors ->
    standardize -> logistic regression.
    k and the regularization strength are chosen on the validation split. Returns
    (test_prob, chosen_k, val_auc).
    """
    from sklearn.feature_extraction.text import CountVectorizer

    best = None
    for k in ks:
        vec = CountVectorizer(analyzer="char", ngram_range=(k, k), lowercase=False)
        Xtr = vec.fit_transform(train_seqs).astype(np.float32).toarray()
        Xtr /= np.maximum(Xtr.sum(1, keepdims=True), 1)
        Xval = vec.transform(val_seqs).astype(np.float32).toarray()
        Xval /= np.maximum(Xval.sum(1, keepdims=True), 1)
        m, C, vauc = fit_probe(Xtr, ytr, Xval, yval, seed=seed)
        if best is None or vauc > best[0]:
            best = (vauc, k, vec, m)
    vauc, k, vec, m = best
    Xte = vec.transform(test_seqs).astype(np.float32).toarray()
    Xte /= np.maximum(Xte.sum(1, keepdims=True), 1)
    return m.predict_proba(Xte)[:, 1], k, vauc


# ======================================================================================
# 9. Newer models: Nucleotide Transformer v3 (masked, single-nucleotide) and Evo 2
# (causal, single-nucleotide)
# Used by the retired DNA_05 notebook (now in _to_delete/dna_notebooks). NOT exercised against the real checkpoints when this was written (no
# Hugging Face access on
# the authoring machine): the logic is tested with tiny random stand-in models, see the
# notes in README.md.
# ======================================================================================
def load_ntv3(name: str, device):
    """Load an NTv3 masked language model (needs trust_remote_code; the weights may be
    gated: accept the terms on the
    model page and log in first). NTv3 reads one token per base; inputs must be padded
    to a multiple of 128.
    Returns a bundle for `ntv3_snv_llr`."""
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = _freeze(
        AutoModelForMaskedLM.from_pretrained(name, trust_remote_code=True), device
    )
    ids = list(tok("ACGT", add_special_tokens=False)["input_ids"])
    if len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError(
            f"Expected one distinct token per nucleotide, got {ids} for 'ACGT'."
        )
    if tok.mask_token_id is None:
        raise ValueError(
            "The tokenizer has no mask token, so masked-position scoring is not possible."
        )
    return dict(
        kind="ntv3",
        name=name,
        tok=tok,
        model=model,
        device=device,
        base_ids=ids,
        mask_id=int(tok.mask_token_id),
        n_params=sum(p.numel() for p in model.parameters()),
    )


def ntv3_snv_llr(bundle, seq: str, batch_size: int = 16, progress=None) -> np.ndarray:
    """
    Score every single-nucleotide change with a masked single-nucleotide model: hide the
    base at position p, read the
    model's distribution over A/C/G/T there, LLR = log p(alt) - log p(ref). One forward
    pass per position (all four
    letters come from the same pass). Returns (L, 4); NaN for the reference
    base and for non-ACGT positions.
    """
    import torch

    tok, model, device = bundle["tok"], bundle["model"], bundle["device"]
    L = len(seq)
    # Tokenize WITHOUT padding and pad here. Tokenizer releases differ in whether (and how)
    # they pad, so we do not depend on that: the token count is checked directly.
    enc = tok(seq, add_special_tokens=False)
    real = np.asarray(enc["input_ids"], dtype=np.int64).reshape(-1)
    if len(real) != L:
        raise ValueError(
            f"Tokenizer did not give one token per base: {L} bases -> {len(real)} tokens "
            f"(first tokens: {tok.convert_ids_to_tokens(real[:8].tolist())})."
        )
    # Pad with N (an unknown base) that the model is allowed to see. Do NOT pad with <pad> and
    # mask it out: checked on real NTv3 weights (ntv3_diagnostic.py), that gives nonsense
    # (log-probabilities around -20000, forward/reverse-complement agreement ~0.05), while
    # N padding or cropping to a multiple of 128 gives sensible, strand-consistent scores.
    n_id = tok("N", add_special_tokens=False)["input_ids"]
    if len(n_id) != 1:
        raise ValueError(f"Expected one token for 'N', got {n_id}.")
    n_pad = (-L) % 128  # the model needs a length that is a multiple of 128
    ids = np.concatenate([real, np.full(n_pad, int(n_id[0]), dtype=np.int64)])
    att = np.ones(L + n_pad, dtype=np.int64)
    base_ids = np.array(bundle["base_ids"])
    out = np.full((L, 4), np.nan)
    todo = [p for p in range(L) if seq[p] in BASE_INDEX]
    it = range(0, len(todo), batch_size)
    if progress is not None:
        it = progress(it)
    with torch.no_grad():
        for s in it:
            part = todo[s : s + batch_size]
            x = np.repeat(ids[None, :], len(part), axis=0)
            x[np.arange(len(part)), part] = bundle["mask_id"]
            m = np.repeat(att[None, :], len(part), axis=0)
            logits = model(
                input_ids=torch.as_tensor(x).to(device),
                attention_mask=torch.as_tensor(m).to(device),
            ).logits.float()
            row = logits[
                torch.arange(len(part)), torch.as_tensor(part)
            ]  # (batch, vocab) at the hidden position
            lp = (
                torch.log_softmax(row, dim=-1)[:, torch.as_tensor(base_ids).to(device)]
                .cpu()
                .numpy()
            )  # (batch, 4)
            for r, p in enumerate(part):
                ref = BASE_INDEX[seq[p]]
                for b in range(4):
                    if b != ref:
                        out[p, b] = lp[r, b] - lp[r, ref]
    return out


class _FnTokenizer:
    """
    Wraps a tokenize-function so it can be called like a Hugging Face tokenizer (only
    what `hyena_snv_llr` needs).
    """

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, seq, add_special_tokens=False, **_):
        return {"input_ids": list(self.fn(seq))}


def load_evo2(name: str, device, require_cuda: bool = True):
    """Load an Evo 2 model through the `evo2` package (pip install evo2; see its README
    for the flash-attn step).
    The 7B models run in bfloat16 on any supported CUDA GPU; the 1B / 20B / 40B models
    need FP8 (Hopper GPUs).
    Returns a bundle that `causal_snv_llr` (alias of `hyena_snv_llr`) can score: one
    token per base, causal.
    """
    import torch

    try:
        from evo2 import Evo2
    except ImportError as e:
        raise ImportError(
            "The `evo2` package is not installed (pip install evo2; needs Linux, CUDA, flash-attn). "
            "Skip this model, or use the hosted NVIDIA API instead."
        ) from e
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "Evo 2 needs a CUDA GPU (the 7B model in bf16 needs a large-memory one)."
        )
    evo = Evo2(name)

    class _Wrap(torch.nn.Module):
        def __init__(self, evo_model):
            super().__init__()
            self.evo = evo_model

        def forward(self, input_ids=None, **_):
            from types import SimpleNamespace

            outputs, _ = self.evo(input_ids)
            return SimpleNamespace(
                logits=outputs[0]
            )  # (batch, length, vocab), as in the Evo 2 README

    tok = _FnTokenizer(evo.tokenizer.tokenize)
    base_ids = list(tok("ACGT")["input_ids"])
    if len(base_ids) != 4:
        raise ValueError(
            f"Expected one token per nucleotide, got {len(base_ids)} for 'ACGT'."
        )
    try:
        n_params = sum(p.numel() for p in evo.model.parameters())
    except Exception:
        n_params = None
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device(device)
    return dict(
        kind="evo2",
        name=name,
        tok=tok,
        model=_Wrap(evo),
        device=dev,
        base_ids=base_ids,
        n_params=n_params,
    )


# same recipe for any causal single-nucleotide model (HyenaDNA, Evo 2)
causal_snv_llr = hyena_snv_llr


def scorer_for(bundle, frames=(0, 3), batch_size: int = 32):
    """
    (function seq -> (L, 4) LLR matrix, cache tag) for any bundle made by load_nt /
    load_hyena / load_ntv3 / load_evo2.
    """
    kind = bundle["kind"]
    if kind == "nt":
        return (
            lambda s: nt_snv_llr(bundle, s, frames=frames, batch_size=batch_size)
        ), f"nt|frames={tuple(frames)}"
    if kind == "ntv3":
        return (
            lambda s: ntv3_snv_llr(bundle, s, batch_size=max(1, batch_size // 2))
        ), "ntv3|masked-position|npad-v2"  # v2: N padding (v1 used <pad>+mask; its cached scores are wrong)
    if kind in ("hyena", "evo2"):
        return (
            lambda s: causal_snv_llr(bundle, s, batch_size=batch_size)
        ), f"{kind}|v1"
    raise ValueError(f"Unknown model kind {kind!r}")


# ======================================================================================
# 10. Plant regulatory sequences (Plant Genomic Benchmark; used by DNA_04)
# NOT exercised against the real hub download when this was written (no Hugging Face
# access on the authoring
# machine). The column names of the hub files were not available either, so the loader
# detects the sequence and
#     label columns instead of assuming names; the logic is tested on synthetic tables.
# ======================================================================================
# license: CC BY-NC-SA 4.0 (non-commercial; share-alike)
PGB_REPO = "InstaDeepAI/plant-genomic-benchmark"
PGB_TASKS = {
    "promoter_strength.leaf": (
        "regression",
        "core-promoter strength measured by STARR-seq in tobacco leaves; 170 bp",
    ),
    "promoter_strength.protoplast": (
        "regression",
        "core-promoter strength measured by STARR-seq in maize protoplasts; 170 bp",
    ),
    "terminator_strength.leaf": (
        "regression",
        "terminator strength in tobacco leaves; 170 bp",
    ),
    "terminator_strength.protoplast": (
        "regression",
        "terminator strength in maize protoplasts; 170 bp",
    ),
    "poly_a.oryza_sativa_indica_group": (
        "classification",
        "polyadenylation sites in rice (indica) vs. non-sites; 400 bp",
    ),
    "poly_a.medicago_truncatula": (
        "classification",
        "polyadenylation sites in barrel medic (a legume) vs. non-sites; 400 bp",
    ),
    "poly_a.trifolium_pratense": (
        "classification",
        "polyadenylation sites in red clover vs. non-sites; 400 bp",
    ),
}


def _standardise_plant(df: pd.DataFrame, regression: bool) -> pd.DataFrame:
    """Find the DNA column and the label column whatever they are called -> columns
    'seq' (upper-case ACGTN) and 'label'.
    Regression: the label is the one numeric (float) column that is not an id/index;
    classification: an integer column.
    """
    seq_col = None
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("str"):
            sample = "".join(df[c].astype(str).head(20)).upper()
            if sample and set(sample) <= set("ACGTN"):
                seq_col = c
                break
    if seq_col is None:
        raise ValueError(f"No DNA column found in columns {list(df.columns)}")
    others = [
        c for c in df.columns if c != seq_col and pd.api.types.is_numeric_dtype(df[c])
    ]
    if regression:
        cand = [c for c in others if pd.api.types.is_float_dtype(df[c])] or others
    else:
        cand = [
            c
            for c in others
            if pd.api.types.is_integer_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])
        ]
    pref = [
        c
        for c in cand
        if c.lower()
        in ("label", "labels", "y", "target", "strength", "value", "score", "class")
    ]
    pool = pref or cand
    if len(pool) != 1:
        raise ValueError(
            f"Cannot tell which column is the label (candidates {pool}, all columns {list(df.columns)}). "
            f"Save the table as seq,label and pre-stage it (see README)."
        )
    lab = df[pool[0]]
    out = pd.DataFrame(
        {
            "seq": df[seq_col].astype(str).str.upper(),
            "label": lab.astype(float) if regression else lab.astype(int),
        }
    )
    return out.reset_index(drop=True)


# --- Plant Genomic Benchmark splice sites (FASTA files, millions of windows) -----------
_SPLICE_LABELS = {
    "1": 1, "0": 0, "pos": 1, "positive": 1, "true": 1, "neg": 0, "negative": 0, "false": 0,
}


def parse_splice_label(header: str) -> int:
    """Read the class from a FASTA header such as '>chrom1_72669|1' (the last explicit
    0/1, pos/neg or true/false token wins)."""
    toks = re.split(r"[\s|,;:_=/>]+", header.lower())
    hits = [_SPLICE_LABELS[t] for t in toks if t in _SPLICE_LABELS]
    if not hits:
        raise ValueError(
            f"No label found in FASTA header {header!r}; edit parse_splice_label() for this format."
        )
    return hits[-1]


def locate_or_download_splice(site: str, split: str, search_dirs, local_dir=None, log=print) -> Path:
    """
    Path of `arabidopsis_thaliana_<site>_<split>.fa` (site = 'donor' | 'acceptor',
    split = 'train' | 'test') from the Plant Genomic Benchmark. Looks in the pre-staged
    folders (directly, or in a 'plant_genomic_benchmark', 'splicing' or 'plant' subfolder),
    then the local data folder, and only then downloads it from the Hugging Face hub
    (the training files are 0.7 to 1.1 GB, the test files 0.1 to 0.2 GB).
    """
    fname = f"arabidopsis_thaliana_{site}_{split}.fa"
    bases = list(clean_dirs(search_dirs))
    if local_dir is not None:
        bases.append(Path(local_dir))
    for base in bases:
        for sub in ("", "plant_genomic_benchmark", "splicing", "plant"):
            f = base / sub / fname
            if f.is_file():
                log(f"✅ {fname}: found in {f.parent}")
                return f
    log(f"⬇️  {fname} is not pre-staged; downloading it from the Hugging Face hub ({PGB_REPO}).")
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(repo_id=PGB_REPO, repo_type="dataset", filename=f"splicing/{fname}")
    )


def sample_splice_fasta(path, per_class: int, seed: int = 0):
    """
    One pass over a splice-site FASTA, keeping a uniform random sample of `per_class`
    sequences of each class (reservoir sampling, so millions of records never sit in
    memory). Sequences with symbols other than ACGT are skipped, so token positions stay
    aligned later. Returns ({0: [seq, ...], 1: [seq, ...]}, {class: n_seen}, n_skipped).
    """
    import random

    rng = random.Random(seed)
    res, seen = {0: [], 1: []}, {0: 0, 1: 0}
    skipped = 0
    header, parts = None, []

    def add(h, seq):
        nonlocal skipped
        seq = seq.upper()
        if set(seq) - set("ACGT"):
            skipped += 1
            return
        lab = parse_splice_label(h)
        seen[lab] += 1
        r = res[lab]
        if len(r) < per_class:
            r.append(seq)
        else:
            j = rng.randrange(seen[lab])
            if j < per_class:
                r[j] = seq

    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if header is not None:
                    add(header, "".join(parts))
                header, parts = line.strip(), []
            else:
                parts.append(line.strip())
    if header is not None:
        add(header, "".join(parts))
    return res, seen, skipped


def _find_plant_files(name: str, base: Path):
    """
    dict split -> path for the splits found under `base` (train and test required;
    validation optional).
    """
    for sub in ("", "plant_genomic_benchmark", "plant", "dna"):
        root = base / sub if sub else base
        found = {}
        for split, aliases in (
            ("train", ("train",)),
            ("validation", ("validation", "valid", "val")),
            ("test", ("test",)),
        ):
            for a in aliases:
                for ext in (".parquet", ".csv", ".tsv"):
                    for p in (root / f"{name}_{a}{ext}", root / name / f"{a}{ext}"):
                        if p.is_file() and split not in found:
                            found[split] = p
        if "train" in found and "test" in found:
            return found
    return None


def locate_or_download_plant_task(name: str, search_dirs, local_dir, log=print) -> dict:
    """
    Return {'train': df, 'validation': df or None, 'test': df}, each with
    columns seq, label.
    Order: 1) a pre-staged folder holding `<name>_train/_test(/_validation)`
    (.parquet/.csv/.tsv) or `<name>/train.*` ...
           2) the local data folder from an earlier run  3) the Hugging Face hub (needs
              `datasets`).
    Hub note: the benchmark ships a loading script. Recent `datasets` releases (4.x) no
    longer run loading scripts, so if the
    download fails, either install `datasets<4`, or load the task on any machine that
    can, save the splits as CSV
    (`seq,label`), and pre-stage them.
    """
    if name not in PGB_TASKS:
        raise KeyError(f"Unknown task {name!r}; choose from {list(PGB_TASKS)}")
    regression = PGB_TASKS[name][0] == "regression"
    local_dir = Path(local_dir)

    def read(found):
        return {
            s: (
                _standardise_plant(_read_table(found[s]), regression)
                if s in found
                else None
            )
            for s in ("train", "validation", "test")
        }

    for base in clean_dirs(search_dirs):
        if base.is_dir():
            f = _find_plant_files(name, base)
            if f:
                log(f"✅ {name}: pre-staged copy in {next(iter(f.values())).parent}")
                return read(f)
    f = _find_plant_files(name, local_dir)
    if f:
        log(f"✅ {name}: already downloaded in {local_dir}")
        return read(f)
    log(
        f"⬇️  {name} is not pre-staged; downloading it from the Hugging Face hub ({PGB_REPO})."
    )
    try:
        from datasets import load_dataset

        try:
            ds = load_dataset(PGB_REPO, task_name=name, trust_remote_code=True)
        except TypeError:  # newer `datasets` dropped the argument
            ds = load_dataset(PGB_REPO, task_name=name)
        out = {}
        for split, keys in (
            ("train", ("train",)),
            ("validation", ("validation", "valid", "val")),
            ("test", ("test",)),
        ):
            key = next((k for k in keys if k in ds), None)
            out[split] = (
                _standardise_plant(ds[key].to_pandas(), regression) if key else None
            )
        if out["train"] is None or out["test"] is None:
            raise ValueError(f"splits found: {list(ds)}")
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"Could not get {name} ({type(e).__name__}: {str(e)[:200]}).\n"
            f"Fix: obtain the task by hand (hub dataset {PGB_REPO}; if the error mentions a loading script, "
            f"`pip install 'datasets<4'`), save each split as `{name}_train.csv`, `{name}_validation.csv` (optional) and "
            f"`{name}_test.csv` with columns seq,label in one of the PRESTAGED_DIRS or in {local_dir}, and re-run this cell."
        ) from None
    local_dir.mkdir(parents=True, exist_ok=True)
    for split, d in out.items():
        if d is not None:
            d.to_csv(local_dir / f"{name}_{split}.csv", index=False)
    log(f"✅ saved to {local_dir}")
    return out


def subsample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """n random rows (all rows if n is None or n >= len(df))."""
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def gc_content(seqs) -> np.ndarray:
    """Fraction of G or C in each sequence (N ignored in the denominator)."""
    out = []
    for s in seqs:
        n = sum(1 for c in s if c in "ACGT")
        out.append(sum(1 for c in s if c in "GC") / max(n, 1))
    return np.asarray(out, float)


# ---- regression statistics
# ---------------------------------------------------------------------------
def regression_metrics(y, p) -> dict:
    """
    Spearman and Pearson correlation, R^2 and RMSE between measured y and
    predicted p."""
    from scipy.stats import pearsonr, spearmanr

    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res, ss_tot = float(((y - p) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return dict(
        spearman=float(spearmanr(y, p)[0]),
        pearson=float(pearsonr(y, p)[0]),
        r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        rmse=float(np.sqrt(ss_res / len(y))),
    )


def regression_metrics_ci(
    y, p, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """
    The same metrics with percentile-bootstrap CIs (resampling test sequences). Returns
    {metric: (value, lo, hi)}.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    base = regression_metrics(y, p)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in base}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        m = regression_metrics(y[i], p[i])
        for k in base:
            boots[k].append(m[k])
    return {
        k: (
            v,
            *[
                float(x)
                for x in np.nanpercentile(
                    boots[k], [100 * alpha / 2, 100 * (1 - alpha / 2)]
                )
            ],
        )
        for k, v in base.items()
    }


def paired_spearman_difference(
    y, p_a, p_b, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
):
    """
    Spearman(a) - Spearman(b) on the SAME test sequences, with a bootstrap CI. (diff,
    lo, hi). CI excluding 0 = a real difference.
    """
    from scipy.stats import spearmanr

    y, p_a, p_b = np.asarray(y, float), np.asarray(p_a, float), np.asarray(p_b, float)
    d0 = spearmanr(y, p_a)[0] - spearmanr(y, p_b)[0]
    rng = np.random.default_rng(seed)
    n, ds = len(y), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        ds.append(spearmanr(y[i], p_a[i])[0] - spearmanr(y[i], p_b[i])[0])
    lo, hi = np.nanpercentile(ds, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d0), float(lo), float(hi)


def fit_ridge(Xtr, ytr, Xval, yval, alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0)):
    """Standardize features, then ridge regression whose strength is chosen on the
    validation split (by Spearman).
    Returns (fitted pipeline, chosen alpha, validation Spearman)."""
    from scipy.stats import spearmanr
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    best, best_rho = None, -2.0
    for a in alphas:
        m = make_pipeline(StandardScaler(), Ridge(alpha=a))
        m.fit(Xtr, ytr)
        rho = spearmanr(yval, m.predict(Xval))[0]
        rho = -1.0 if np.isnan(rho) else rho
        if rho > best_rho:
            best, best_rho = (m, a), rho
    return best[0], best[1], best_rho


def kmer_ridge_scores(train_seqs, ytr, val_seqs, yval, test_seqs, ks=(3, 4, 5, 6)):
    """The no-neural-network baseline for regression: k-mer frequencies ->
    standardize -> ridge.
    k and the regularization are chosen on the validation split. Returns (test_pred,
    chosen_k, val_spearman).
    """
    from sklearn.feature_extraction.text import CountVectorizer

    best = None
    for k in ks:
        vec = CountVectorizer(analyzer="char", ngram_range=(k, k), lowercase=False)
        Xtr = vec.fit_transform(train_seqs).astype(np.float32).toarray()
        Xtr /= np.maximum(Xtr.sum(1, keepdims=True), 1)
        Xval = vec.transform(val_seqs).astype(np.float32).toarray()
        Xval /= np.maximum(Xval.sum(1, keepdims=True), 1)
        m, a, vrho = fit_ridge(Xtr, ytr, Xval, yval)
        if best is None or vrho > best[0]:
            best = (vrho, k, vec, m)
    vrho, k, vec, m = best
    Xte = vec.transform(test_seqs).astype(np.float32).toarray()
    Xte /= np.maximum(Xte.sum(1, keepdims=True), 1)
    return m.predict(Xte), k, vrho
