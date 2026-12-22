"""
dna_utils.py -- helpers for the DNA-model notebooks (DNA_01 to DNA_04).

Keep this file in the same folder as the notebooks.

What lives here (so the notebooks can stay focused on the story):
  * finding data: look in "pre-staged" directories first, download only if the files are
    missing
  * labeled DNA classification tasks (GenomicBenchmarks): pre-staged lookup, then
    download
  * plant regulatory-sequence tasks (Plant Genomic Benchmark: promoter strength,
    splice-site windows, ...): pre-staged lookup, then download; ridge-regression
    probes and regression statistics
  * loading Nucleotide Transformer, NT v2, AgroNT, DNABERT-2 and HyenaDNA, with load-time
    compatibility shims for their downloaded model code
  * frozen embeddings (mean pooling, or reading specific tokens) with an on-disk cache;
    linear probes with confidence intervals
  * a small, dependency-free LoRA implementation and training loop (for the
    frozen-vs-fine-tuned comparison)
  * small statistics helpers (Spearman and AUC with bootstrap CIs, paired differences)

Conventions used everywhere
  * sequences are upper-case ACGTN strings, 5'->3', on the forward strand of the source
    dataset
  * `BASES` is the order A, C, G, T
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

BASES = "ACGT"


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


# ======================================================================================
# 2. Models: device and loading helpers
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


# ---- Compatibility shims for remote model code (HyenaDNA, DNABERT-2, NT v2)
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


# ======================================================================================
# 4. Labeled DNA classification tasks (GenomicBenchmarks, Gresova et al. 2023, BMC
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
    for sub in ("", "genomic_benchmarks", "dna"):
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
# 5. Frozen embeddings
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
# 6. LoRA, written out in full (so there is nothing hidden) + a small fine-tuning loop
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
# 7. Plant regulatory sequences (Plant Genomic Benchmark; used by DNA_04)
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
