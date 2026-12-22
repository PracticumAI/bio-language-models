# bio-language-models

Hands-on workshop material on **biological sequence language models**: protein models (ESM-2, ProtBERT, ProtT5, ESM C) and DNA models (Nucleotide Transformer, DNABERT-2, HyenaDNA, AgroNT, NTv3, Evo 2), taught with examples from **crop and livestock genomics**.

The course is slide decks plus Jupyter notebooks, run on a Slurm cluster (GPU recommended) or in a workshop setting. A recurring cast keeps the notebooks readable: Dr. Rivera is a computational biologist at an agricultural genomics institute, and Dr. Brandt is a plant and animal breeder who asks the skeptical questions. The notebooks teach how to test whether a model actually helps, with baselines and confidence intervals, rather than how to get a headline number.

## Repository layout

| Folder | Contents |
|---|---|
| `presentations/` | Four slide decks (`01_` to `04_`), one per topic block below |
| `01_Pfam_Classification/` | Protein family classification with frozen embeddings (`Pfam_01` to `Pfam_05`, plus `pfam_utils.py`) |
| `02_DNA_Models/` | DNA language models (`DNA_01` to `DNA_04`, plus `dna_utils.py`) |
| `images/` | Figures used by notebooks and decks |
| `pyproject.toml`, `environment.yml` | uv and conda environments, same package list (see "Environments") |

Keep each `*_utils.py` next to the notebooks that import it, and run notebooks with their own folder as the working directory. Runs create git-ignored folders and files (`data/`, `.cache/`, `dna_results/`, `pfam_results/`, `pfam_summary.json`, and `01_Pfam_Classification/pfam_data_prep/`). The notebooks are committed with the outputs of one complete run on a GPU cluster; file paths in those outputs are shown as `/path/to/bio-language-models`.

## Quick start

1. `uv sync --python 3.12` (or create the conda environment from `environment.yml`), then open the notebooks with that environment as the kernel.
2. Protein labs: run `Pfam_01` first. It builds the data splits that `Pfam_02` to `Pfam_05` read. `Pfam_04` ends with the comparison table, which uses every model run so far.
3. DNA labs: run `DNA_01` to `DNA_04` in order. Each notebook has a `QUICK = True` switch that shrinks it to a short check that everything runs.
4. Optional: put a Hugging Face token in a `.env` file at the repo root (`HF_TOKEN=...`) to avoid anonymous rate limits.

## Course map

| Deck | Notebooks | Topic |
|---|---|---|
| `01_LLMs_to_Biological_Sequences.pptx` | `Pfam_01` to `Pfam_04` | From language models to protein and DNA sequences; Pfam classification with ProtBERT, ESM-2 and ProtT5 |
| `02_DNA_Language_Models.pptx` | `DNA_01` | Tokenizers, the DNA model zoo (including plant-trained models) |
| `03_Using_DNA_Models.pptx` | `DNA_02` to `DNA_04` | Frozen embeddings vs fine-tuning, fair comparisons, crop promoters |
| `04_Sequence_to_Function_Models.pptx` | `Pfam_05` | Newer models (ESM C, NTv3, Evo 2) and sequence-to-function models (Enformer, Borzoi, AlphaGenome), their limits and licenses |

### Protein labs (`01_Pfam_Classification/`)

| Notebook | What it does |
|---|---|
| `Pfam_01_data_prep.ipynb` | Builds one cleaned, balanced Pfam dataset with fixed train, validation and test splits (the "sealed exam" shared by all model notebooks) |
| `Pfam_02_ProtBERT.ipynb` | Frozen ProtBERT embeddings plus a lightweight classifier |
| `Pfam_03_ESM-2.ipynb` | Same protocol with ESM-2 |
| `Pfam_04_ProtT5.ipynb` | Same protocol with the ProtT5 encoder; holds the verdict comparison table |
| `Pfam_05_ESMC.ipynb` | Same exam with ESM C 300M. Needs transformers >= 5.16 (the standard environment has it). Candidate model ids are tried in order: `biohub/ESMC-300M`, `biohub/ESMC-300M-hf`, `Synthyra/ESMplusplus_small` |

All model notebooks keep Hugging Face downloads in `./.cache/huggingface` inside the repo (the cache cell runs before the library import), re-fingerprint the exam files, and log runs to `pfam_summary.json` so only runs on the same data are compared.

### DNA labs (`02_DNA_Models/`)

Run in order; each has a matching deck.

| Notebook | Deck | What it does | Needs |
|---|---|---|---|
| `DNA_01_Tokenizers_and_Embeddings.ipynb` | `02_DNA_Language_Models.pptx` | Cuts *Arabidopsis* splice-site windows four ways, measures how edits change tokens, then asks whether a frozen Nucleotide Transformer embedding can find a donor site: mean pooling vs reading the token at the site, against k-mer and position-aware baselines, with bootstrap CIs | GPU helpful; about 1.3 GB of data on the first run (or pre-stage it) |
| `DNA_02_Frozen_Embedding_Benchmark.ipynb` | `03_Using_DNA_Models.pptx` | NT, DNABERT-2 and HyenaDNA frozen embeddings and a linear probe vs a k-mer baseline on two GenomicBenchmarks tasks (human), with CIs and paired differences | GPU recommended |
| `DNA_03_Frozen_vs_LoRA.ipynb` | `03_Using_DNA_Models.pptx` | Frozen probe vs trained head vs LoRA (hand-written, no `peft` needed) at several training sizes | GPU (about 7 GB of GPU memory; about 12 min on a 22 GB GPU; QUICK switch available) |
| `DNA_04_Plant_Promoter_Strength.ipynb` | `03_Using_DNA_Models.pptx` | **Crop promoter strength** (Plant Genomic Benchmark, tobacco leaf and maize protoplast STARR-seq): frozen AgroNT 1B, NT-500M human-ref and NT v2 500M multi-species plus ridge regression vs GC-content and k-mer baselines, Spearman with bootstrap CIs, a learning curve over training-set size, a k-mer + embedding combined model, and a leaf-to-protoplast transfer test | GPU recommended |

`dna_utils.py` holds the helpers (data lookup, scoring recipes, baselines, statistics, plant-benchmark loaders).

## Environments

- **One environment for every notebook**, built with uv from `pyproject.toml`: `uv sync --python 3.12` (`.python-version` pins 3.12). Python must stay at 3.11 or 3.12: the Plant Genomic Benchmark loader needs `datasets<4`, whose `dill` breaks on Python 3.14.
- It uses `transformers>=5.16`. The old `transformers==4.28.1` pin (for DNABERT-2) is no longer needed: `dna_utils.py` patches the transformers 4 era remote code (DNABERT-2, HyenaDNA, NT v2) while it loads. Those patches are described in the comments next to `_tf_compat`, `_torch_jit_compat` and `_patch_legacy_pretrained`.
- **Status:** every notebook has been run end to end on a GPU cluster in this environment (Python 3.12, transformers 5.27.1, torch 2.16), and the committed outputs come from those runs. Timing that was measured: `DNA_03` takes about 12 minutes on a 22 GB GPU.
- `environment.yml` is a conda mirror of the `pyproject.toml` package list (Python 3.12); keep the two in step. Install a CUDA build of `torch` separately on a GPU cluster if the default does not match its drivers.
- Models that need a Hugging Face token (none of the current notebooks require one) read `HF_TOKEN` from a `.env` file at the repo root (git-ignored); the cache cell in each notebook handles it.

## Data: pre-staged first, download second

Each notebook looks for its data in `PRESTAGED_DIRS` (edit that list in the settings cell) and downloads only what is missing. The default list includes `$BIOAI_DATA_DIR`, `/blue/bioai/data`, `/orange/bioai/data`, `/data/bioai`, `<repo>/data` and `~/bioai_data` (directly, or in a task subfolder such as `genomic_benchmarks/`, `dna/` or `plant_genomic_benchmark/`). The environment variable name `BIOAI_DATA_DIR` and these site paths are unchanged by the rename: they are placeholders for your own shared data location. Model weights follow `HF_HOME` if it is already set (for example a shared model cache), otherwise `./.cache/huggingface`.

| Data | Used by | Notes |
|---|---|---|
| Pfam families | Pfam_01 to Pfam_05 | Built by `Pfam_01`, then reused as fixed splits |
| GenomicBenchmarks `human_nontata_promoters`, `human_enhancers_cohn` (**human**) | DNA_02, DNA_03 | Pre-stage as `<task>_train.csv` and `<task>_test.csv` (columns `seq,label`; `.parquet` and `.tsv` also work). Otherwise downloaded from the Hugging Face hub (`katarinagresova/Genomic_Benchmarks_<task>`, needs `datasets`) and cached as CSV |
| Plant Genomic Benchmark `splicing` FASTA files for *Arabidopsis* (`arabidopsis_thaliana_donor_train.fa` about 1.1 GB, `..._donor_test.fa` 160 MB; the acceptor files are similar) | DNA_01 | Pre-stage them directly in a `PRESTAGED_DIRS` folder or in a `plant_genomic_benchmark` / `splicing` subfolder; otherwise they are downloaded with `huggingface_hub`. Headers look like `>chrom1_72669|1` (the last field is the class); only about 2% of windows are real sites, so the notebook samples equal numbers of each class |
| Plant Genomic Benchmark `promoter_strength.leaf` and `.protoplast` (170 bp, plants) | DNA_04 | Pre-stage as `<task>_train.csv`, `<task>_validation.csv`, `<task>_test.csv` (columns `seq,label`). The hub copy (`InstaDeepAI/plant-genomic-benchmark`) uses a loading script, which fails on `datasets` 4.x: use `datasets<4` or pre-stage the CSVs |

Please cite:
- Grešová K, et al. Genomic Benchmarks. BMC Genomic Data 24:25 (2023). doi:10.1186/s12863-023-01123-8.
- Mendoza-Revilla J, et al. A foundational large language model for edible plant genomes (AgroNT and the Plant Genomic Benchmark). Communications Biology 7:835 (2024). doi:10.1038/s42003-024-06465-2.
- Jores T, et al. Synthetic promoter designs enabled by a comprehensive analysis of plant core promoters. Nature Plants 7:842–855 (2021). doi:10.1038/s41477-021-00932-y.

## Models

Downloaded from Hugging Face on first use; set `HF_HOME` to a shared folder to use pre-staged copies.

- Protein: ESM-2 (150M), ProtBERT, `Rostlab/prot_t5_xl_half_uniref50-enc` (ProtT5 encoder), ESM C 300M.
- `InstaDeepAI/nucleotide-transformer-500m-human-ref` (DNA_01 to DNA_04).
- `zhihan1996/DNABERT-2-117M` (needs `trust_remote_code`).
- `LongSafari/hyenadna-medium-160k-seqlen-hf` (needs `trust_remote_code`; the notebook skips it if it cannot load).
- DNA_04: `InstaDeepAI/agro-nucleotide-transformer-1b` (AgroNT, plants) and `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` (needs `trust_remote_code`). Both CC BY-NC-SA 4.0: non-commercial use only.

Licenses differ between models and datasets; deck 04 has a license table. Check each before any use beyond teaching.

## Use of AI disclosure

AI was used to help design this course. All AI generated text and code has been reviewed. All AI generated images have been noted.
