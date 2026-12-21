"""
ntv3_diagnostic.py -- is the NTv3 zero-shot result real, or an artefact of how we feed it?

Why: in DNA_05 the NTv3 scores barely agree between the forward and reverse-complement
strand (rho about 0.04, against 0.44 and 0.86 for the Nucleotide Transformer v1 models), and
they do not track the measured effects. That pattern is either "this score carries no
information here" or "the input is not in a form the model handles". This script separates the two.

What it does, for a few Kircher elements, under three ways of making the length a multiple of 128:
  crop : cut the element to the largest multiple of 128 (no padding at all)
  pad  : pad with the <pad> token and mask it out (what DNA_05 does)
  N    : pad with N tokens that the model is allowed to see
and reports, per element and mode:
  * masked-base recovery: hide one base, how often is the model's top choice (among A/C/G/T)
    the true base? Compare with the composition baseline (always guess the commonest base).
    A model that reads this DNA should beat that clearly.
  * strand agreement: rho between the forward and reverse-complement scores of the same variants
  * rho between the mean disruption score and the measured |effect|, next to the best no-AI baseline

How to read it:
  * recovery near the composition baseline in every mode -> the model is not using this context
    well (very short windows are far from its training windows), whatever the padding.
  * crop is much better than pad or N -> padding is the problem; fix it in ntv3_snv_llr.
  * all modes alike and low -> the score is not informative here; the DNA_05 result is genuine.

Run from this folder, with the project environment and a GPU:
    python ntv3_diagnostic.py                  (default elements: TERT-HEK LDLR SORT1)
    python ntv3_diagnostic.py F9 HBG1
Results are also saved to ../dna_results/ntv3_diagnostic.csv
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

MODEL_ID = "InstaDeepAI/NTv3_pretrained"
DEFAULT_ELEMENTS = ["TERT-HEK", "LDLR", "SORT1"]
MIN_TAGS = 10
BATCH_SIZE = 16

# ---- same environment setup as the notebooks (must happen before Hugging Face is imported)
here = Path(__file__).resolve().parent
repo_root = here.parent if (here.parent / "environment.yml").exists() else here


def load_hf_token(env_file):
    """Read HF_TOKEN from the .env file at the repo root (never printed)."""
    if not env_file.is_file():
        return False
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        if line.startswith("#") or not sep or key.strip() != "HF_TOKEN":
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
            value = value[1:-1]
        else:
            value = value.split(" #")[0].strip()
        if value:
            os.environ["HF_TOKEN"] = value
            os.environ["HUGGING_FACE_HUB_TOKEN"] = value
            return True
    return False


print("HF_TOKEN from .env:", load_hf_token(repo_root / ".env"))
if not os.environ.get("HF_HOME"):
    hf_root = repo_root / ".cache" / "huggingface"
    (hf_root / "hub").mkdir(parents=True, exist_ok=True)
    (hf_root / "transformers").mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_root)
    os.environ["HF_HUB_CACHE"] = str(hf_root / "hub")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_root / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(hf_root / "transformers")

sys.path.insert(0, str(here))
import pandas as pd  # noqa: E402

import dna_utils as du  # noqa: E402

BI = du.BASE_INDEX


# ---- scoring pieces ---------------------------------------------------------------------
def scan(bundle, seq, pad_mode, batch_size=BATCH_SIZE):
    """Hide each ACGT position in turn; return (L, 4) log-probabilities of A, C, G, T there
    (log-softmax over the whole vocabulary, then the four bases picked out)."""
    import torch

    tok, model, device = bundle["tok"], bundle["model"], bundle["device"]
    L = len(seq)
    real = np.asarray(tok(seq, add_special_tokens=False)["input_ids"], dtype=np.int64).reshape(-1)
    if len(real) != L:
        raise ValueError(f"{L} bases gave {len(real)} tokens")
    n_pad = (-L) % 128
    if pad_mode == "pad":
        fill, fill_mask = tok.pad_token_id, 0
    elif pad_mode == "N":
        fill, fill_mask = tok("N", add_special_tokens=False)["input_ids"][0], 1
    else:
        raise ValueError(pad_mode)
    ids = np.concatenate([real, np.full(n_pad, int(fill), dtype=np.int64)])
    att = np.concatenate([np.ones(L, dtype=np.int64), np.full(n_pad, fill_mask, dtype=np.int64)])
    base_ids = torch.as_tensor(np.array(bundle["base_ids"])).to(device)
    out = np.full((L, 4), np.nan)
    todo = [p for p in range(L) if seq[p] in BI]
    with torch.no_grad():
        for s in range(0, len(todo), batch_size):
            part = todo[s : s + batch_size]
            x = np.repeat(ids[None, :], len(part), axis=0)
            x[np.arange(len(part)), part] = bundle["mask_id"]
            m = np.repeat(att[None, :], len(part), axis=0)
            logits = model(
                input_ids=torch.as_tensor(x).to(device),
                attention_mask=torch.as_tensor(m).to(device),
            ).logits.float()
            row = logits[torch.arange(len(part)), torch.as_tensor(part)]
            lp = torch.log_softmax(row, dim=-1)[:, base_ids].cpu().numpy()
            out[part] = lp
    return out


def llr_from_lp(lp, seq):
    """(L, 4) log-probabilities -> (L, 4) LLR = log p(alt) - log p(ref); NaN at the reference base."""
    llr = np.full_like(lp, np.nan)
    for p, ch in enumerate(seq):
        if ch in BI:
            r = BI[ch]
            llr[p] = lp[p] - lp[p, r]
            llr[p, r] = np.nan
    return llr


def masked_recovery(lp, seq):
    """Top-1 accuracy among A/C/G/T, mean log p(true base) renormalised over the four bases,
    and the accuracy of always guessing the commonest base."""
    pos = [p for p, ch in enumerate(seq) if ch in BI]
    true = np.array([BI[seq[p]] for p in pos])
    sub = lp[pos]
    acc = float((sub.argmax(axis=1) == true).mean())
    lp4 = sub - np.logaddexp.reduce(sub, axis=1, keepdims=True)
    mean_lp = float(lp4[np.arange(len(pos)), true].mean())
    comp = float(np.bincount(true, minlength=4).max() / len(true))
    return acc, mean_lp, comp


def main(elements):
    mpra_path = du.locate_or_download_mpra(
        [os.environ.get("BIOAI_DATA_DIR"), str(repo_root / "data")],
        repo_root / "data" / "kircher_mpra",
    )
    mpra = du.load_mpra(mpra_path, release="GRCh38")
    device = du.resolve_device()
    print("Device:", device)
    bundle = du.load_ntv3(MODEL_ID, device)
    print(f"Loaded {MODEL_ID}: {bundle['n_params'] / 1e6:.0f}M parameters\n")

    rows = []
    for el in elements:
        d_el = mpra[mpra["element"] == el]
        seq, start = du.element_reference(d_el)
        snv = du.snv_table(d_el, seq, start, min_tags=MIN_TAGS)
        for mode in ("crop", "pad", "N"):
            if mode == "crop":
                Lc = (len(seq) // 128) * 128
                if Lc < 128:
                    continue
                s, pm = seq[:Lc], "pad"
            else:
                s, pm = seq, mode
            print(f"{el}: mode={mode}, {len(s)} bases ...", flush=True)
            lp_f = scan(bundle, s, pm)
            rc = du.revcomp(s)
            lp_r = scan(bundle, rc, pm)
            llr_f = llr_from_lp(lp_f, s)
            llr_r = du.to_forward_coordinates(llr_from_lp(lp_r, rc))
            d = snv[snv["idx"] < len(s)].copy()
            f = du.variant_scores(d, llr_f)
            r = du.variant_scores(d, llr_r)
            disruption = -np.nanmean(np.stack([f, r]), axis=0)
            feats = du.baseline_features(d, s)
            base_rho = max(
                (du.spearman(feats[c], d["abs_effect"]) for c in feats),
                key=lambda v: v if np.isfinite(v) else -9,
            )
            acc, mean_lp, comp = masked_recovery(lp_f, s)
            rows.append(
                dict(
                    element=el,
                    mode=mode,
                    bases=len(s),
                    recovery_acc=round(acc, 3),
                    composition_acc=round(comp, 3),
                    mean_logp_true=round(mean_lp, 3),
                    strand_rho=round(du.spearman(f, r), 3),
                    rho_vs_effect=round(du.spearman(disruption, d["abs_effect"]), 3),
                    best_baseline_rho=round(base_rho, 3),
                )
            )
    res = pd.DataFrame(rows)
    print("\n" + res.to_string(index=False))
    print("\nUniform guessing: accuracy 0.25, mean log p(true) = -1.386")
    out_dir = repo_root / "dna_results"
    out_dir.mkdir(exist_ok=True)
    res.to_csv(out_dir / "ntv3_diagnostic.csv", index=False)
    print("Saved", out_dir / "ntv3_diagnostic.csv")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_ELEMENTS)
