# DNA Models: hands-on notebooks

New, streamlined DNA-model lab (replaces the older `dna_ppt` / `dna_notebooks` material once approved; those folders are left untouched).

Run the notebooks in order; each goes with a deck in `presentations/` (the protein deck is `01_...`, the DNA decks continue from `02_...`).

| Notebook | Deck | What it does | Needs |
|---|---|---|---|
| `DNA_01_Zero_Shot_Regulatory_Variants.ipynb` | `02_From_Variants_to_Medicine.pptx` | The "wow": zero-shot scoring of measured regulatory variants (Kircher et al. 2019 MPRA) with Nucleotide Transformer and HyenaDNA, against no-AI baselines and the replicate ceiling, with bootstrap CIs. | GPU helpful |
| `DNA_02_Tokenizers_and_Embeddings.ipynb` | `03_DNA_Language_Models.pptx` | Cuts the same DNA four ways, measures how edits change tokens, embeds with NT at several layers, compares with a 4-mer baseline. | CPU ok |
| `DNA_03_Frozen_Embedding_Benchmark.ipynb` | `04_Using_DNA_Models.pptx` | NT, DNABERT-2 and HyenaDNA frozen embeddings + linear probe vs a k-mer baseline on two GenomicBenchmarks tasks, with CIs and paired differences. | GPU recommended |
| `DNA_04_Frozen_vs_LoRA.ipynb` | `04_Using_DNA_Models.pptx` | Frozen probe vs trained head vs LoRA (hand-written, no `peft` needed) at several training sizes. | GPU, about 1 h (QUICK switch available) |

`dna_utils.py` holds the helpers (data lookup, scoring recipes, baselines, statistics). Keep it next to the notebooks.

## Data
`elements.tsv.gz` (~3 MB), pinned to a commit of https://github.com/kircherlab/MPRA_SaturationMutagenesis. The notebook looks in these places first and downloads only if the file is missing:
`$BIOAI_DATA_DIR`, `/blue/bioai/data`, `/orange/bioai/data`, `/data/bioai`, `<repo>/data`, `~/bioai_data` (directly, or in an `mpra/`, `kircher_mpra/` or `dna/` subfolder). Edit `PRESTAGED_DIRS` in the settings cell for your system.

Please cite: Kircher M, et al. Saturation mutagenesis of twenty disease-associated regulatory elements at single base-pair resolution. Nature Communications 10:3583 (2019). doi:10.1038/s41467-019-11526-w (raw data: GEO GSE126550).

## GenomicBenchmarks data (notebooks 2, 3, 4)
`human_nontata_promoters` and `human_enhancers_cohn` (Grešová et al. 2023, BMC Genomic Data 24:25, doi:10.1186/s12863-023-01123-8). Pre-stage as `<task>_train.csv` and `<task>_test.csv` (columns `seq,label`; `.parquet`/`.tsv` also work) in any folder in `PRESTAGED_DIRS` (or in a `genomic_benchmarks/` subfolder). Otherwise the notebook downloads `katarinagresova/Genomic_Benchmarks_<task>` from the Hugging Face hub (needs `datasets`) and saves a CSV copy.

## Models (downloaded from Hugging Face on first use; set `HF_HOME` to a shared folder to use pre-staged copies)
- `InstaDeepAI/nucleotide-transformer-500m-human-ref` and `...-500m-1000g`
- `zhihan1996/DNABERT-2-117M` (needs `trust_remote_code`)
- `LongSafari/hyenadna-medium-160k-seqlen-hf` (needs `trust_remote_code`; the notebook skips it if it cannot load)

## Transformers version
`environment.yml` currently pins `transformers==4.28.1`. The new code does not need that pin and was exercised on transformers 5.x with small random models. A newer version is needed for `peft`, newer NT checkpoints and Caduceus, but the custom (`trust_remote_code`) DNABERT-2 and HyenaDNA code was written for older versions and may break: test on the cluster after upgrading.

## Tested how
Logic was tested with tiny random models, synthetic benchmark data (download and pre-staged paths) and, for DNA_01, the real MPRA table. Real Hugging Face downloads, GPU runs, the real GenomicBenchmarks download (its column names are auto-detected) and the DNABERT-2/HyenaDNA remote code have **not** been run yet, so please run DNA_01 first and report problems.
