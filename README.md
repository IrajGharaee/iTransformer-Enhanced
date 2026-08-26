# Moderating Overfitting in Enhanced iTransformer Variants

This repository contains the code, experiment notebooks, and writeups for a benchmark and
ablation study of architectural extensions to [iTransformer](https://arxiv.org/abs/2310.06625)
across 16+ long-term time-series forecasting datasets.

Four custom model variants (baseline `iTransformer`, `iTransformerAVG`, `iTransformerMSTT`,
`iTransformerEnhanced`) are benchmarked, and a fifth (`iTransformerEnhancedTuned`) is introduced
to address overfitting observed in `Enhanced`. A six-variant ablation then isolates which part of
the moderation package is actually responsible for the change in behavior. The full writeup,
including the motivation, methodology, results tables, and the (inconclusive-but-documented)
mechanistic investigation, is in `doc.pdf`.

## How to read this repo

Start with `doc.pdf` for the full narrative. Everything else here is the supporting code and raw
output that produced it. `slide.pdf` is a condensed presentation version of the same material.

## Files

### `main.ipynb`
The main experiment notebook (Google Colab). Run top to bottom. Sections, in order:

1. **Import Libraries** — standard Python/PyTorch/HuggingFace stack.
2. **Download Datasets** — mounts Google Drive for a persistent on-disk cache
   (`/content/drive/MyDrive/ts_datasets_cache`), then downloads/prepares each dataset family:
   NOAA Local Climatological Data (4 stations), PEMS-BAY traffic sensor network, the
   [Time-Series-Library](https://huggingface.co/datasets/thuml/Time-Series-Library) collection
   (ETT, Electricity, Exchange-Rate, Traffic, Weather, National Illness, M4), and ECL / Air
   Quality benchmark CSVs.
3. **Loading Data, Configuring Models and Running Experiments** — defines
   `UnifiedTSDataset` (a generic sliding-window dataset wrapper), the `DATASET_REGISTRY`,
   `create_loaders`, model config classes, `build_model`, `train_and_evaluate`, and the
   `run_experiments` driver that trains/evaluates a set of models on a set of datasets and
   appends results to a CSV log.
4. **Experiments on iTransformer / AVG / MSTT / Enhanced** — the main 16-dataset benchmark,
   run dataset family by dataset family (M4, ETT/Weather/Electricity/Traffic, Exchange Rate,
   ILI, PEMS-BAY, NOAA stations, ECL, Air Quality). This produced the plots in
   `Experiments_on_iTransformer.pdf`.
5. **Experiments on iTransformerEnhancedTuned** — same sweep restricted to the tuned model,
   used for the Section 8 "Tuned vs. Enhanced" comparison in `doc.pdf`.
6. **Ablation Study** — defines `ABLATION_VARIANTS` (`Tuned_Full`, `Tuned_NoBypass`,
   `Tuned_GateOff`, `Tuned_FullKernels`, `Tuned_NoBypass_FullKernels`, `Tuned_RegOnly`) and
   `run_ablation()`, which trains every variant on every dataset in `ABLATION_DATASETS`. This
   produced `ablation_results.pdf`.
7. **Investigating the Mechanism** — the gate-weight distribution diagnostic (bimodality/GMM
   analysis of the learned gate corrections on Traffic vs. PEMS-BAY, pooled and per-sensor).
   Produced `gate_distribution_v2.png`. The corresponding write-up, including the corrected
   version of this analysis and the resulting per-dataset gate-selection probe, is in
   `doc.pdf` Section 9.

**Note:** this notebook was written for Google Colab (`google.colab.drive`, `%cd`, Drive-backed
caching) and expects the `models/` folder to be uploaded to `/content/models/` before running.

### `tests.ipynb`
A separate, exploratory notebook that benchmarks *established* forecasting models (not the
custom ones above) as external reference points, mostly using the
[Time-Series-Library](https://github.com/thuml/Time-Series-Library) repo and
[Chronos](https://github.com/amazon-science/chronos-forecasting):

- ETT on Autoformer (via Time-Series-Library)
- Weather (NOAA LCD stations) on Chronos (zero-shot foundation model forecasting)
- Weather on PatchTST and DLinear (via Time-Series-Library)
- National Illness (ILI) on FEDformer
- Electricity (UCI) on TFT
- PEMS-BAY and METR-LA traffic on Informer
- M4 on NHiTS (via NeuralForecast)
- Exchange Rate on DLinear, with a prediction-horizon sweep (96/192/336)

This notebook is independent of `main.ipynb` and `models/` — it clones Time-Series-Library and
installs its own dependencies inline. It exists to sanity-check where the custom iTransformer
variants stand relative to other published architectures, but those numbers are not the focus of
`doc.pdf`.

### `models/`
Standalone PyTorch model definitions, importable independently of the notebooks
(`sys.path.append(...)`, then `from models.X import Y`).

| File | Model | Description |
|---|---|---|
| `iTransformer.py` | `iTransformer` | Faithful reimplementation of the original iTransformer: RevIN normalization, inverted per-variate linear embedding, standard multi-head full attention across variates, linear projection to the forecast horizon. Includes `Configs_iTransformer` and a `train_and_evaluate_iTransformer` helper. |
| `iTransformerAVG.py` | `iTransformer_AVG` | Adds **A**daptive **V**ariable **G**ating: a small MLP pools each variate's embedding to a scalar, and rescales the whole variate token by `2*sigmoid(logits) ∈ (0, 2)` before attention. Everything else matches the baseline. |
| `iTransformerMSTT.py` | `iTransformerMSTT` | Replaces the single linear embedding with a **M**ulti-**S**cale **T**emporal **T**okenizer: the per-variate series is embedded via a linear branch plus parallel Conv1D branches (kernel sizes 3/7/15 by default), pooled and fused with a linear layer. No gating. |
| `iTransformer_AVG_MSTT.py` | `iTransformerEnhanced` | Combines AVG + MSTT (MSTT tokenizer feeding into the AVG gate before attention). Also includes a `gate_type` option (`context_rescaling` vs. `feature_sigmoid`) and a `plot_gate_heatmap` visualization helper. This is the model that wins on 11/16 benchmark datasets but overfits severely on several others (see `doc.pdf` Section 6). |
| `iTransformerEnhancedTuned.py` | `iTransformerEnhancedTuned` | The moderation package built on top of `Enhanced` to control that overfitting: (A) separate, higher dropout for the tokenizer/gate plus AdamW weight decay, (B) a reduced-capacity tokenizer (fewer kernel branches, lightweight softmax-mixture fusion instead of a full linear fusion layer), (C) a linear-warmup + cosine-decay LR schedule (`make_warmup_cosine_schedule`), and (D) a bounded, residual, *stochastic* gate (`tanh(logits) * gate_scale` added rather than multiplied, with a configurable probability of skipping the gate entirely during training). Includes `Config_EnhancedTuned` and `train_and_evaluate_tuned`. Every one of these four changes is independently toggleable via config kwargs, which is what the ablation study in `main.ipynb` exploits. |

All models share the same forward-pass contract: input `[B, seq_len, N]` → output
`[B, pred_len, N]` (the `Enhanced`/`Tuned` variants additionally return the gate
logits/weights).

### `doc.pdf`
The full paper: *"Moderating Overfitting in Enhanced iTransformer Variants: A Benchmark and
Ablation Study Across Multi-Domain Forecasting Tasks."* 16 pages. Covers the four model
architectures, the 16-dataset benchmark setup and results, `Enhanced`'s overfitting behavior,
the `Tuned` moderation package and its results, the 6-variant ablation, the (inconclusive) gate
mechanism investigation, the resulting per-dataset gate-selection probe, and a discussion/
conclusion. This is the primary document — everything else in the repo is supporting material.

### `slide.pdf`
15-slide presentation summarizing `doc.pdf`.

### `Experiments_on_iTransformer.pdf`
Train/test MSE curves (per epoch) for all four main models (`iTransformer`, `iTransformerAVG`,
`iTransformerMSTT`, `iTransformerEnhanced`) on each of the 16+ benchmark datasets, one dataset
per page, each annotated with the winning model and its improvement over the baseline. Generated
from the results of the "Experiments on iTransformer, iTransformerAVG, iTransformerMSTT and
iTransformerEnhanced" section of `main.ipynb`.

### `ablation_results.pdf`
Same style of train/test MSE curve plots, but for the 6 ablation variants
(`Tuned_Full`, `Tuned_FullKernels`, `Tuned_GateOff`, `Tuned_NoBypass`,
`Tuned_NoBypass_FullKernels`, `Tuned_RegOnly`) across the 8 datasets used in the ablation study.
Generated from the "Ablation Study" section of `main.ipynb`.

### `gate_distribution_v2.png`
Output of the "Investigating the Mechanism" section of `main.ipynb`: histograms of the learned
gate correction values for Traffic vs. PEMS-BAY, shown both pooled (every sample × sensor pair)
and aggregated per-sensor (mean correction per sensor over the validation set), used to test
whether sensors split into a "suppressed" vs. "pass-through" group. Referenced in `doc.pdf`
Section 9.2.

## Running the notebooks

Both notebooks were developed and run on Google Colab and assume:
- A Google Drive mount for dataset/checkpoint caching (`main.ipynb`).
- GPU runtime (`torch.cuda.is_available()` is used to pick the device, but training will just be
  slow on CPU).
- For `main.ipynb`: the `models/` folder uploaded to `/content/models/` so the
  `sys.path.append('/content/models/')` + `from models.X import Y` imports resolve.
- For `tests.ipynb`: internet access to clone
  [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and install its
  requirements, plus `chronos-forecasting`, `sktime`, `neuralforecast`/`kagglehub` for the
  M4/NHiTS section, and NOAA/UCI/Kaggle downloads for the respective sections.

Neither notebook is structured to be run as a plain script outside Colab without adjusting the
Drive-mount and path-dependent cells.
#   i T r a n s f o r m e r - E n h a n c e d  
 