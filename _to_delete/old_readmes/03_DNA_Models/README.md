# DNA Models: hands-on notebooks

New, streamlined DNA-model lab (replaces the older `dna_ppt` / `dna_notebooks` material once approved; those folders are left untouched).

Run the notebooks in order; each goes with a deck in `presentations/` (the protein deck is `01_...`, the DNA decks continue from `02_...`).

| Notebook | Deck | What it does | Needs |
|---|---|---|---|
| `DNA_01_Zero_Shot_Regulatory_Variants.ipynb` | `02_From_Variants_to_Traits.pptx` | The "wow": zero-shot scoring of measured regulatory variants (Kircher et al. 2019 MPRA) with Nucleotide Transformer and HyenaDNA, against no-AI baselines and the replicate ceiling, with bootstrap CIs. | GPU helpful |
| `DNA_02_Tokenizers_and_Embeddings.ipynb` | `03_DNA_Language_Models.pptx` | Cuts the same DNA four ways, measures how edits change tokens, embeds with NT at several layers, compares with a 4-mer baseline. | CPU ok |
| `DNA_03_Frozen_Embedding_Benchmark.ipynb` | `04_Using_DNA_Models.pptx` | NT, DNABERT-2 and HyenaDNA frozen embeddings + linear probe vs a k-mer baseline on two GenomicBenchmarks tasks, with CIs and paired differences. | GPU recommended |
| `DNA_04_Frozen_vs_LoRA.ipynb` | `04_Using_DNA_Models.pptx` | Frozen probe vs trained head vs LoRA (hand-written, no `peft` needed) at several training sizes. | GPU, about 1 h (QUICK switch available) |
| `DNA_05_Newer_DNA_Models.ipynb` | `05_Sequence_to_Function_Models.pptx` | DNA_01's exam repeated with newer models: Nucleotide Transformer v3 (100M, 650M) and optionally Evo 2 7B, with NT v1 as the anchor. Same data, baselines, ceiling and statistics, so results are comparable. | GPU; Evo 2 needs a large-memory CUDA GPU. Use `environment_newmodels.yml` |
| `DNA_06_Plant_Promoter_Strength.ipynb` | `04_Using_DNA_Models.pptx` | Crop promoter strength (Plant Genomic Benchmark, tobacco leaf and maize protoplast STARR-seq): frozen AgroNT 1B, NT-500M human-ref and NT v2 500M multi-species + ridge regression vs GC-content and k-mer baselines, Spearman with bootstrap CIs, and a leaf-to-protoplast transfer test. | GPU recommended; runs in `environment.yml` |

`dna_utils.py` holds the helpers (data lookup, scoring recipes, baselines, statistics). Keep it next to the notebooks.

## Data
`elements.tsv.gz` (~3 MB), pinned to a commit of https://github.com/kircherlab/MPRA_SaturationMutagenesis. The notebook looks in these places first and downloads only if the file is missing:
`$BIOAI_DATA_DIR`, `/blue/bioai/data`, `/orange/bioai/data`, `/data/bioai`, `<repo>/data`, `~/bioai_data` (directly, or in an `mpra/`, `kircher_mpra/` or `dna/` subfolder). Edit `PRESTAGED_DIRS` in the settings cell for your system.

Please cite: Kircher M, et al. Saturation mutagenesis of twenty disease-associated regulatory elements at single base-pair resolution. Nature Communications 10:3583 (2019). doi:10.1038/s41467-019-11526-w (raw data: GEO GSE126550).

## Plant data (DNA_06)
Plant Genomic Benchmark (`InstaDeepAI/plant-genomic-benchmark`, Mendoza-Revilla et al. 2024, doi:10.1038/s42003-024-06465-2; licence CC BY-NC-SA 4.0, non-commercial). Tasks used: `promoter_strength.leaf` and `promoter_strength.protoplast` (170 bp, from Jores et al. 2021, doi:10.1038/s41477-021-00932-y). Pre-stage as `<task>_train.csv`, `<task>_validation.csv`, `<task>_test.csv` (columns `seq,label`) in any `PRESTAGED_DIRS` folder. The hub copy uses a loading script, which fails on `datasets` 4.x: use `datasets<4` or pre-stage the CSVs.

## Human data in DNA_01-05
The Kircher MPRA and GenomicBenchmarks tasks are human. They are kept because no equivalent crop or livestock saturation-mutagenesis set was identified; the notebooks say so and point to DNA_06 for crops.

## GenomicBenchmarks data (notebooks 2, 3, 4)
`human_nontata_promoters` and `human_enhancers_cohn` (Grešová et al. 2023, BMC Genomic Data 24:25, doi:10.1186/s12863-023-01123-8). Pre-stage as `<task>_train.csv` and `<task>_test.csv` (columns `seq,label`; `.parquet`/`.tsv` also work) in any folder in `PRESTAGED_DIRS` (or in a `genomic_benchmarks/` subfolder). Otherwise the notebook downloads `katarinagresova/Genomic_Benchmarks_<task>` from the Hugging Face hub (needs `datasets`) and saves a CSV copy.

## Models (downloaded from Hugging Face on first use; set `HF_HOME` to a shared folder to use pre-staged copies)
- `InstaDeepAI/nucleotide-transformer-500m-human-ref` and `...-500m-1000g`
- `zhihan1996/DNABERT-2-117M` (needs `trust_remote_code`)
- `LongSafari/hyenadna-medium-160k-seqlen-hf` (needs `trust_remote_code`; the notebook skips it if it cannot load)
- DNA_06: `InstaDeepAI/agro-nucleotide-transformer-1b` (AgroNT, plants, CC BY-NC-SA 4.0) and `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` (needs `trust_remote_code`).
- DNA_05: `InstaDeepAI/NTv3_100M_pre` and `InstaDeepAI/NTv3_650M_pre` (need `trust_remote_code`; may be gated: accept the terms on the model page and log in; licence is non-commercial as last read, so check). The NTv3 model page notes that a revised release exists, so check the collection for current names.
- DNA_05, optional: Evo 2 `evo2_7b` through the `evo2` package (not a Hugging Face id). The 7B models run in bfloat16 on a supported CUDA GPU; the 1B, 20B and 40B models need FP8 on Hopper GPUs. The notebook skips Evo 2 with a message if it cannot load.

## Two environments
`environment.yml` (old `transformers` pin, for DNABERT-2) runs DNA_01-04 and DNA_06. `environment_newmodels.yml` (`transformers>=5.16`) runs DNA_05 and the ESM C protein notebook (`Pfam_05_ESMC`). `environment.yml` also installs `mamba-ssm` and `causal-conv1d` for Caduceus, but no lab uses Caduceus (deck 03 now says so); they can fail to build and could be dropped.

## Transformers version
`environment.yml` currently pins `transformers==4.28.1`. The new code does not need that pin and was exercised on transformers 5.x with small random models. A newer version is needed for `peft`, newer NT checkpoints and Caduceus, but the custom (`trust_remote_code`) DNABERT-2 and HyenaDNA code was written for older versions and may break: test on the cluster after upgrading.

## Tested how
DNA_05 and the new helpers in `dna_utils.py` (`load_ntv3`, `ntv3_snv_llr`, `load_evo2`, `scorer_for`) were run end to end only with tiny random stand-in models on a synthetic MPRA table (including the Evo 2 skip path); the scoring maths was checked against direct computation. The real NTv3 and Evo 2 checkpoints have **not** been run: check the NTv3 tokenizer behaviour (one token per base, padding to a multiple of 128) and the Evo 2 install on the first real run.

Logic was tested with tiny random models, synthetic benchmark data (download and pre-staged paths) and, for DNA_01, the real MPRA table. Real Hugging Face downloads, GPU runs, the real GenomicBenchmarks download (its column names are auto-detected) and the DNABERT-2/HyenaDNA remote code have **not** been run yet, so please run DNA_01 first and report problems.


DNA_06 and the plant helpers in `dna_utils.py` were run end to end only with stub models and synthetic CSVs. The real Plant Genomic Benchmark download (column names are auto-detected, not verified) and real AgroNT / NT v2 loading have **not** been run.
