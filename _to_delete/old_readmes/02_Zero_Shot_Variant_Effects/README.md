# Zero-shot variant effects (follow-up to the Pfam lab)

Two notebooks that use protein language models as **scorers** (no training, no labels):

| Notebook | Question |
|---|---|
| `ZS_01_Mutation_Effects.ipynb` | Do masked-LM log-odds scores rank the effects of single mutations in five enzymes (ProteinGym DMS data)? Compares ESM-2 8M/35M/150M/650M, ProtBERT, BLOSUM62 and an experiment-vs-experiment ceiling. |
| `ZS_02_Active_Site.ipynb` | Is the model confident at UniProt-annotated active/binding/metal-binding residues? |

Both need `zs_utils.py` in the same folder; run them with the notebook folder as the working directory.
Run `ZS_01` first (its model scores are cached in `zs_results/` and reused by `ZS_02`).

Course framing is agricultural (crop and livestock genomics). ProteinGym has few crop or livestock proteins, so the five enzymes are kept as general examples; swap in your own assay data if you have a crop or livestock protein with measured variants.

## Data (pre-staged first, download second)
Each notebook looks for the ProteinGym files in `PRESTAGED_DIRS` (edit that list in the settings cell, or set the
environment variable `BIOAI_DATA_DIR`). A folder can hold the unzipped assay CSVs or the ProteinGym zip itself.
Anything not found is downloaded into `data/proteingym/`. Model weights follow `HF_HOME` if it is already set
(e.g. a shared model cache), otherwise `./.cache/huggingface`.
