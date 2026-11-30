# NVIDIA structured-data-models (SDM): traced walkthrough

Runnable scripts that print the data at every stage of SDM, first on NVIDIA's own quickstart, then on the Chinook database that RIGOR maps to OWL. Everything was tested on **Windows 11 with CPU-only torch 2.10 and SDM 0.2.1**.

## Setup (isolated from RIGOR's environment)

```powershell
python -m venv .venv-sdm --system-site-packages   # reuses the installed torch/pandas/sklearn
.venv-sdm\Scripts\pip install structured-data-models
# Chinook data (public sample DB)
curl -L -o sdm_walkthrough\data\Chinook_Sqlite.sqlite https://github.com/lerocha/chinook-database/releases/download/v1.4.5/Chinook_Sqlite.sqlite
```

Pretrained weights download automatically on first use from Hugging Face (`nvidia/Kumo-Tabular`, `nvidia/Kumo-Relational`) to `~/.cache/huggingface`.

| Script | What it shows | CPU time | Result |
|---|---|---|---|
| `01_quickstart_traced.py` | NVIDIA quickstart (breast cancer, 569 rows), every stage printed, including raw per-member logits and embeddings | ~20 s | accuracy 0.974 (baseline 0.755) |
| `02_chinook_track_genre.py` | Predict `Track_hasGenre` (10 classes) with **KumoTabular** on a flat table: intrinsic columns only vs. columns from hand-written FK joins | ~15 s | 0.522 → **0.950** (baseline 0.387) |
| `03_chinook_relational.py` | Same task with **KumoRelational**: unjoined tables plus FK relationships, and the model walks the links itself | ~10 s | **0.970** |

Run with `.venv-sdm\Scripts\python sdm_walkthrough\<script>.py`. `SDM_SIZE=small|medium|large` sets the KumoTabular size (default `small`, 27.5M parameters).

Script 03 uses a plain random split and script 02 a stratified one, so compare them loosely.

## Data flow (what the stages print)

```
pandas DataFrame                      ── stage 1
  │  sdm.infer_stypes()               ── stage 2   column → numerical | categorical | datetime | text | id
  ▼
TableTensor (columns grouped by stype) ── stage 3   .numerical [R, n_num] float, .categorical.code [R, n_cat] int + categories
  │  split rows
  ├── x_context, y_context  (labelled rows = the "training data")
  └── x_query               (rows to predict)        ── stage 4
  │
  ▼  Recipe.features / Recipe.target, FITTED ON CONTEXT ONLY, once per ensemble member (E)  ── stage 5
     numerical : standardize → clip → random choice{identity, power, robust, rank-gauss} → random sign flip
     categorical: align → add category counts → to numbers → same numerical pipeline
     target    : align classes → random class shift   |   regression: standardize
     + random column shuffle per member   → E differently-viewed copies of the same data
  │  same fitted transforms replayed on x_query
  ▼
Pretrained in-context-learning transformer (no gradient training)   ── stages 6–8
     KumoTabular  : cell encoder (column-wise + row-wise attention) → row vectors (512-d)
                    → dataset-level transformer: query rows attend to labelled context rows
     KumoRelational: per-table row encoders → GNN message passing along FK edges (num_hops)
                    → same in-context transformer on the task rows
  │  raw output [E, R_query, classes]   (regression: [E, R_query, 999 quantiles])
  ▼  Recipe.output: average the E members → softmax   (regression: sort quantiles, trimmed mean)
TableTensor of probabilities [R_query, classes]  → .to_pandas()   ── stage 9
```

Key point: `fit()` doesn't train anything. It runs the context through the network once and caches the attention keys and values. `predict()` then runs only the query rows against that cache. To use new data, you swap the context; no retraining is needed.

## How this connects to RIGOR

- Each Chinook prediction is a candidate triple `<track> :Track_hasGenre <genre>` with a confidence (`output/track_genre_predictions.csv`).
- Script 02 → 03 shows that the FK links RIGOR turns into object properties (`Track_hasAlbum`, `Album_hasArtist`) carry most of the predictive signal. KumoRelational can use them directly from a `RelatedTables` description, which could be generated from a RIGOR ontology.
