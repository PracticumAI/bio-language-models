# DNA Models: hands-on notebooks

New, streamlined DNA-model lab (replaces the older `dna_ppt` / `dna_notebooks` material once approved; those folders are left untouched).

| Notebook | Status | What it does |
|---|---|---|
| `DNA_03_Zero_Shot_Regulatory_Variants.ipynb` | ready for testing | Zero-shot scoring of ~30,000 measured regulatory variants (Kircher et al. 2019 saturation-mutagenesis MPRA) with Nucleotide Transformer (masked, 6-mer) and HyenaDNA (causal). Compared against no-AI baselines and the experiment-vs-experiment ceiling, with bootstrap CIs. |

`dna_utils.py` holds the helpers (data lookup, scoring recipes, baselines, statistics). Keep it next to the notebooks.

## Data
`elements.tsv.gz` (~3 MB), pinned to a commit of https://github.com/kircherlab/MPRA_SaturationMutagenesis. The notebook looks in these places first and downloads only if the file is missing:
`$BIOAI_DATA_DIR`, `/blue/bioai/data`, `/orange/bioai/data`, `/data/bioai`, `<repo>/data`, `~/bioai_data` (directly, or in an `mpra/`, `kircher_mpra/` or `dna/` subfolder). Edit `PRESTAGED_DIRS` in the settings cell for your system.

Please cite: Kircher M, et al. Saturation mutagenesis of twenty disease-associated regulatory elements at single base-pair resolution. Nature Communications 10:3583 (2019). doi:10.1038/s41467-019-11526-w (raw data: GEO GSE126550).

## Models (downloaded from Hugging Face on first use; set `HF_HOME` to a shared folder to use pre-staged copies)
- `InstaDeepAI/nucleotide-transformer-500m-human-ref` and `...-500m-1000g`
- `LongSafari/hyenadna-medium-160k-seqlen-hf` (needs `trust_remote_code`; the notebook skips it if it cannot load)

## Tested how
Logic was tested with tiny random models and the real data table. Real Hugging Face downloads, GPU runs and the HyenaDNA remote code have not been run yet.
