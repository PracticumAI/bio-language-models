# bio-language-models

Hands-on workshop material on **biological sequence language models**: protein models (ESM-2, ProtBERT, ProtT5, ESM C) and DNA models (Nucleotide Transformer, DNABERT-2, HyenaDNA, AgroNT, NTv3, Evo 2), taught with examples from **crop and livestock genomics**.

The course is slide decks plus Jupyter notebooks, run on a Slurm cluster (GPU recommended) or in a workshop setting. A recurring cast keeps the notebooks readable: Dr. Rivera is a computational biologist at an agricultural genomics institute, and Dr. Brandt is a plant and animal breeder who asks the skeptical questions. The notebooks teach how to test whether a model actually helps, with baselines, ceilings and confidence intervals, rather than how to get a headline number.

## Repository layout

| Folder | Contents |
|---|---|
| `presentations/` | Five slide decks (`01_` to `05_`), one per topic block below |
| `01_Pfam_Classification/` | Protein family classification with frozen embeddings (`Pfam_01` to `Pfam_05`, plus `pfam_utils.py`) |
| `02_Zero_Shot_Variant_Effects/` | Protein models as scorers, no training (`ZS_01`, `ZS_02`, plus `zs_utils.py`) |
| `03_DNA_Models/` | DNA language models (`DNA_01` to `DNA_06`, plus `dna_utils.py`) |
| `images/` | Figures used by notebooks and decks |
| `environment.yml`, `environment_newmodels.yml` | Conda environments (see "Environments") |
| `_to_delete/` | Superseded material kept for review, not part of the course |

Keep each `*_utils.py` next to the notebooks that import it, and run notebooks with their own folder as the working directory.

## Course map

| Deck | Notebooks | Topic |
|---|---|---|
| `01_LLMs_to_Biological_Sequences.pptx` | `Pfam_01` to `Pfam_04` | From language models to protein and DNA sequences; Pfam classification with ProtBERT, ESM-2 and ProtT5 |
| `02_From_Variants_to_Traits.pptx` | `DNA_01` | Zero-shot scoring of regulatory variants, against baselines and the experimental ceiling |
| `03_DNA_Language_Models.pptx` | `DNA_02` | Tokenizers, the DNA model zoo (including plant-trained models) |
| `04_Using_DNA_Models.pptx` | `DNA_03`, `DNA_04`, `DNA_06` | Frozen embeddings vs fine-tuning, fair comparisons, crop promoters |
| `05_Sequence_to_Function_Models.pptx` | `Pfam_05`, `DNA_05` | Newer models (ESM C, NTv3, Evo 2) and sequence-to-function models (Enformer, Borzoi, AlphaGenome), their limits and licenses |

The zero-shot protein labs (`ZS_01`, `ZS_02`) follow the Pfam lab and have no dedicated deck.

### Protein labs (`01_Pfam_Classification/`)

| Notebook | What it does |
|---|---|
| `Pfam_01_data_prep.ipynb` | Builds one cleaned, balanced Pfam dataset with fixed train, validation and test splits (the "sealed exam" shared by all model notebooks) |
| `Pfam_02_ProtBERT.ipynb` | Frozen ProtBERT embeddings plus a lightweight classifier |
| `Pfam_03_ESM-2.ipynb` | Same protocol with ESM-2 |
| `Pfam_04_ProtT5.ipynb` | Same protocol with the ProtT5 encoder; holds the verdict comparison table |
| `Pfam_05_ESMC.ipynb` | Same exam with ESM C 300M. Needs `environment_newmodels.yml` (transformers >= 5.16). Candidate model ids are tried in order: `biohub/ESMC-300M`, `biohub/ESMC-300M-hf`, `Synthyra/ESMplusplus_small` |

All model notebooks keep Hugging Face downloads in `./.cache/huggingface` inside the repo (the cache cell runs before the library import), re-fingerprint the exam files, and log runs to `pfam_summary.json` so only runs on the same data are compared.

### Zero-shot protein labs (`02_Zero_Shot_Variant_Effects/`)

Two notebooks use protein language models as **scorers** (no training, no labels):

| Notebook | Question |
|---|---|
| `ZS_01_Mutation_Effects.ipynb` | Do masked-LM log-odds scores rank the effects of single mutations in five enzymes (ProteinGym DMS data)? Compares ESM-2 8M/35M/150M/650M, ProtBERT, BLOSUM62 and an experiment-vs-experiment ceiling |
| `ZS_02_Active_Site.ipynb` | Is the model confident at UniProt-annotated active, binding and metal-binding residues? |

Run `ZS_01` first: its model scores are cached in `zs_results/` and reused by `ZS_02`. ProteinGym has few crop or livestock proteins, so the five enzymes are kept as general examples; swap in your own assay data if you have a crop or livestock protein with measured variants.

### DNA labs (`03_DNA_Models/`)

Run in order; each has a matching deck.

| Notebook | Deck | What it does | Needs |
|---|---|---|---|
| `DNA_01_Zero_Shot_Regulatory_Variants.ipynb` | `02_From_Variants_to_Traits.pptx` | Zero-shot scoring of measured regulatory variants (Kircher et al. 2019 MPRA, **human**) with Nucleotide Transformer and HyenaDNA, against no-AI baselines and the replicate ceiling, with bootstrap CIs | GPU helpful |
| `DNA_02_Tokenizers_and_Embeddings.ipynb` | `03_DNA_Language_Models.pptx` | Cuts the same DNA four ways, measures how edits change tokens, embeds with NT at several layers, compares with a 4-mer baseline | CPU ok |
| `DNA_03_Frozen_Embedding_Benchmark.ipynb` | `04_Using_DNA_Models.pptx` | NT, DNABERT-2 and HyenaDNA frozen embeddings and a linear probe vs a k-mer baseline on two GenomicBenchmarks tasks (human), with CIs and paired differences | GPU recommended |
| `DNA_04_Frozen_vs_LoRA.ipynb` | `04_Using_DNA_Models.pptx` | Frozen probe vs trained head vs LoRA (hand-written, no `peft` needed) at several training sizes | GPU, about 1 h (QUICK switch available) |
| `DNA_05_Newer_DNA_Models.ipynb` | `05_Sequence_to_Function_Models.pptx` | DNA_01's exam repeated with Nucleotide Transformer v3 (100M, 650M) and optionally Evo 2 7B, with NT v1 as the anchor. Same data, baselines, ceiling and statistics | GPU; Evo 2 needs a large-memory CUDA GPU. Use `environment_newmodels.yml` |
| `DNA_06_Plant_Promoter_Strength.ipynb` | `04_Using_DNA_Models.pptx` | **Crop promoter strength** (Plant Genomic Benchmark, tobacco leaf and maize protoplast STARR-seq): frozen AgroNT 1B, NT-500M human-ref and NT v2 500M multi-species plus ridge regression vs GC-content and k-mer baselines, Spearman with bootstrap CIs, and a leaf-to-protoplast transfer test | GPU recommended; runs in `environment.yml` |

`dna_utils.py` holds the helpers (data lookup, scoring recipes, baselines, statistics, plant-benchmark loaders).

## Environments

- `environment.yml` (env name `bio-language-models`) pins `transformers==4.28.1` for DNABERT-2's custom code. It runs `Pfam_01` to `Pfam_04`, `ZS_01`, `ZS_02` and `DNA_01` to `DNA_04` and `DNA_06`.
- `environment_newmodels.yml` (env name `bio-language-models-newmodels`, `transformers>=5.16`) runs `Pfam_05` and `DNA_05`. It has not been tested on the cluster.
- `environment.yml` also installs `mamba-ssm` and `causal-conv1d` for Caduceus, but no lab uses Caduceus (the decks only mention it). They can fail to build and could be dropped.
- The new code does not need the old `transformers` pin and was exercised on transformers 5.x with small random models. A newer version is needed for `peft`, newer NT checkpoints and Caduceus, but the custom (`trust_remote_code`) DNABERT-2 and HyenaDNA code was written for older versions and may break after an upgrade: test on the cluster.
- If you created the old `BioAI` conda environment or Jupyter kernel, create the new one (`conda env create -f environment.yml`). The Pfam notebooks now show the kernel name `bio-language-models`.

## Data: pre-staged first, download second

Each notebook looks for its data in `PRESTAGED_DIRS` (edit that list in the settings cell) and downloads only what is missing. The default list includes `$BIOAI_DATA_DIR`, `/blue/bioai/data`, `/orange/bioai/data`, `/data/bioai`, `<repo>/data` and `~/bioai_data` (directly, or in a task subfolder such as `mpra/`, `kircher_mpra/`, `dna/`, `genomic_benchmarks/`). The environment variable name `BIOAI_DATA_DIR` and these site paths are unchanged by the rename: they are placeholders for your own shared data location. Model weights follow `HF_HOME` if it is already set (for example a shared model cache), otherwise `./.cache/huggingface`.

| Data | Used by | Notes |
|---|---|---|
| Pfam families | Pfam_01 to Pfam_05 | Built by `Pfam_01`, then reused as fixed splits |
| ProteinGym assays | ZS_01, ZS_02 | A folder of unzipped assay CSVs or the ProteinGym zip. Anything not found is downloaded into `data/proteingym/` |
| Kircher MPRA `elements.tsv.gz` (about 3 MB, **human**) | DNA_01, DNA_05 | Pinned to a commit of https://github.com/kircherlab/MPRA_SaturationMutagenesis. Kept because no crop or livestock saturation-mutagenesis set was identified |
| GenomicBenchmarks `human_nontata_promoters`, `human_enhancers_cohn` (**human**) | DNA_02, DNA_03, DNA_04 | Pre-stage as `<task>_train.csv` and `<task>_test.csv` (columns `seq,label`; `.parquet` and `.tsv` also work). Otherwise downloaded from the Hugging Face hub (`katarinagresova/Genomic_Benchmarks_<task>`, needs `datasets`) and cached as CSV |
| Plant Genomic Benchmark `promoter_strength.leaf` and `.protoplast` (170 bp, plants) | DNA_06 | Pre-stage as `<task>_train.csv`, `<task>_validation.csv`, `<task>_test.csv` (columns `seq,label`). The hub copy (`InstaDeepAI/plant-genomic-benchmark`) uses a loading script, which fails on `datasets` 4.x: use `datasets<4` or pre-stage the CSVs |

Please cite:
- Kircher M, et al. Saturation mutagenesis of twenty disease-associated regulatory elements at single base-pair resolution. Nature Communications 10:3583 (2019). doi:10.1038/s41467-019-11526-w (raw data: GEO GSE126550).
- Grešová K, et al. Genomic Benchmarks. BMC Genomic Data 24:25 (2023). doi:10.1186/s12863-023-01123-8.
- Mendoza-Revilla J, et al. A foundational large language model for edible plant genomes (AgroNT and the Plant Genomic Benchmark). Communications Biology 7:835 (2024). doi:10.1038/s42003-024-06465-2.
- Jores T, et al. Synthetic promoter designs enabled by a comprehensive analysis of plant core promoters. Nature Plants 7:842–855 (2021). doi:10.1038/s41477-021-00932-y.

## Models

Downloaded from Hugging Face on first use; set `HF_HOME` to a shared folder to use pre-staged copies.

- Protein: ESM-2 (8M to 650M), ProtBERT, `Rostlab/prot_t5_xl_half_uniref50-enc` (ProtT5 encoder), ESM C 300M.
- `InstaDeepAI/nucleotide-transformer-500m-human-ref` and `...-500m-1000g`.
- `zhihan1996/DNABERT-2-117M` (needs `trust_remote_code`).
- `LongSafari/hyenadna-medium-160k-seqlen-hf` (needs `trust_remote_code`; the notebook skips it if it cannot load).
- DNA_06: `InstaDeepAI/agro-nucleotide-transformer-1b` (AgroNT, plants) and `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` (needs `trust_remote_code`). Both CC BY-NC-SA 4.0: non-commercial use only.
- DNA_05: `InstaDeepAI/NTv3_pretrained` (revised NTv3 release; needs `trust_remote_code`). The revised models are gated, with one access request covering all of them: accept the terms on the model page and put `HF_TOKEN=...` in a `.env` file at the repo root (git-ignored); the notebooks read it in their cache cell. The weights are under the InstaDeep Open Model Licence, non-commercial use only, so check it. The 2025 checkpoints (`NTv3_100M_pre`, `NTv3_650M_pre`) are marked legacy.
- DNA_05, optional: Evo 2 `evo2_7b` through the `evo2` package (not a Hugging Face id). The 7B models run in bfloat16 on a supported CUDA GPU; the 1B, 20B and 40B models need FP8 on Hopper GPUs. The notebook skips Evo 2 with a message if it cannot load.

Licenses differ between models and datasets; deck 05 has a license table. Check each before any use beyond teaching.

## Testing status (read before teaching)

- DNA_05, DNA_06 and the new helpers in `dna_utils.py` (`load_ntv3`, `ntv3_snv_llr`, `load_evo2`, `scorer_for`, and the plant-benchmark helpers) were run end to end only with tiny random stand-in models on synthetic data (including the Evo 2 skip path and the DNA_06 transfer step). The scoring math was checked against direct computation. Numbers from those runs are meaningless.
- DNA_01 was also run on the real MPRA table.
- **Not yet run:** real Hugging Face downloads, GPU runs, the real GenomicBenchmarks and Plant Genomic Benchmark downloads (column names are auto-detected, not verified), real AgroNT, NT v2, NTv3, ESM C and Evo 2 checkpoints, and the DNABERT-2 and HyenaDNA remote code. Please run `DNA_01` first and report problems. On the first real run, check the NTv3 tokenizer (one token per base, padding to a multiple of 128), the ESM C ids and the Evo 2 install.
- Decks contain claims from memory and published summaries (for example Enformer input length, approximate genome sizes, the PlantCAD2 training data, license terms). Verify against the original sources before presenting.
- AI-assisted content (text, code and slides) should be checked against authoritative sources before it is used for teaching or any decision.
