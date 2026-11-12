<div align="center">

# Synthetic geometric supervision for segmenting, tracing and counting natural fibers in smartphone images

### Synthetic geometric supervision for segmenting, tracing and counting natural fibers in smartphone images

**One smartphone photograph in, continuous fibers, fiber identities and a fiber count out, without a single manually labelled pixel.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)
![Paper](https://img.shields.io/badge/Paper-under%20review%20at%20COMPAG-orange)

[Paper (preprint)](paper/CottonCross_preprint.pdf) · [Quick start](#-quick-start) · [Results](#-results-at-a-glance) · [Reproduce the paper](#-reproducing-the-paper)

<img src="docs/images/overview.png" width="92%" alt="Framework overview">

</div>

---

## ✨ Why CottonCross?

Natural fibers are traded on their length, fineness and maturity, but measuring them usually needs a laboratory instrument. A smartphone photograph is cheap and available anywhere. Turning it into fiber-level measurements is hard, though, for three reasons:

- 🏷️ **No ground truth.** Faint, crossing fibers cannot be labelled reliably at pixel level.
- 🔀 **Crossings break identities.** Thresholding and thinning remove the junction where two fibers cross.
- 🔢 **Counting is not segmentation.** Length hides in crossings and bundles, and a count should say when it cannot be trusted.

CottonCross solves all three with **six designs in four modules**:

| | Module | What it solves | Headline result |
|:-:|---|---|---|
| 🎨 | **Geometry-first renderer** | Training without real pixel labels | 6 pixel-aligned label types from one set of curves |
| 🧠 | **BCFX-Net** | Faint fibers among debris and board texture | Dice **0.926**, precision **+3.2–3.9** points |
| 🧵 | **Junction reconstruction + PairNet** | Lost crossings and ambiguous identities | Missed crossings **53% → 44%**, wrong pairs **−38%** |
| 📊 | **FiberCount** | Counting with uncertainty, no ruler needed | **61 / 64** photographs counted correctly |

```mermaid
flowchart LR
    A["📱 Smartphone<br/>photograph"] --> B["🧠 BCFX-Net<br/>18 maps"]
    B --> C["🧵 Junction reconstruction<br/>+ PairNet matching"]
    B --> D["📊 FiberCount<br/>(configuration C)"]
    C --> E["Fiber tracks<br/>tracks.json"]
    D --> F["Count + posterior<br/>counts.csv"]
    R["🎨 Geometry-first renderer"] -. trains .-> B
    R -. trains .-> C
```

---

## 📈 Results at a glance

<p align="center"><img src="docs/images/results_at_a_glance.png" width="95%" alt="Key results"></p>

<p align="center"><img src="docs/images/segmentation_results.png" width="80%" alt="Segmentation by layout and per canvas"></p>

BCFX-Net has the best Dice and centerline F1 in **every** fiber layout and scores higher than both baselines on most individual test canvases (sign test, *p* < 10⁻²³), while using **42% fewer parameters** than CFX-Net.

### On real smartphone photographs

<p align="center"><img src="docs/images/real_photos.jpg" width="95%" alt="Real photographs"></p>

BCFX-Net keeps faint fibers continuous, keeps both fibers at a crossing and ignores debris on the board.

---

## 🔬 How it works

<details open>
<summary><b>1 · Geometry-first synthetic supervision</b></summary>
<br>

Fibers are rendered as curled, faint, crossing and bundled curves on real carrier-board textures. Occupancy, centerline, crossing, orientation, multiplicity and instance labels are all read from the **same** sampled curves, so they are exact by construction, including labels no annotator can draw.

<p align="center"><img src="docs/images/synthetic_supervision.png" width="90%" alt="Synthetic supervision"></p>
</details>

<details>
<summary><b>2 · BCFX-Net: cross-scale segmentation with learned background suppression</b></summary>
<br>

A full-resolution stream keeps fibers only a few pixels wide; a quarter-resolution stream sees long-range continuity. A background branch learns where debris and board texture are and subtracts a non-negative penalty from the fiber logits.

<p align="center"><img src="docs/images/bcfxnet.png" width="90%" alt="BCFX-Net"></p>
</details>

<details>
<summary><b>3 · Identity-preserving tracing: junction reconstruction + PairNet</b></summary>
<br>

The crossing heatmap restores junctions removed by thinning. PairNet scores every port pair from a junction crop, and an exact joint matching chooses the best consistent pairs.

<p align="center"><img src="docs/images/tracing.png" width="90%" alt="Tracing pipeline"></p>
<p align="center"><img src="docs/images/tracing_examples.png" width="90%" alt="Tracing examples"></p>
</details>

<details>
<summary><b>4 · FiberCount: probabilistic counting with uncertainty</b></summary>
<br>

Ten calibrated parameters explain four aggregate measurements through a latent count and a latent single-fiber length. The averaged posterior of three network seeds gives the count and how far it can be trusted.

<p align="center"><img src="docs/images/fibercount.png" width="90%" alt="FiberCount"></p>
</details>

---

## 🚀 Quick start

> **Two configurations, two sets of weights.** Segmentation and tracing use **configuration S** (18 output channels); counting uses the separate **configuration C** (19 channels, with an additional endpoint map). The weights are not interchangeable.

### Installation

Run from the repository root (Python 3.10 or later; the paper used PyTorch 2.6). Inference runs on CPU or CUDA; training should use CUDA.

```bash
python -m pip install -e .
python scripts/tools/check_assets.py --group s pairnet c
```

### Assets

Code, configurations and numerical records are tracked in git. Photographs, synthetic images and `.pt` weights are distributed separately; unpack them so that the original directory structure is preserved.

| Asset | Download |
|---|---|
| 🏋️ Trained weights (configurations S and C, PairNet) | GitHub Release `v1.0.0`: *link to be added* |
| 🖼️ Photographs, board tiles, synthetic corpora | Zenodo, DOI *to be added* |

The [asset manifest](docs/assets.json) lists the size and SHA-256 checksum of every asset; `check_assets.py` reports anything missing or mismatched.

### 🧵 Segment and trace one photograph

```bash
python scripts/05_segment.py --input data/real/raw/p002_i01.jpg --out outputs/tracing_example
```

Loads `runs/bcfxnet_s42/best.pt` and the PairNet of the same seed, then writes `mask.png`, `centerline.png`, `overlay.png`, `tracks.json` and `metadata.json`. Track coordinates are relative to the cropped ROI; the offset in the original photograph is stored in `roi_xyxy`.

| `--tracing` option | Paper configuration |
|---|---|
| `basic` | Base graph, geometric pairing |
| `reconstructed` | Reconstructed graph, geometric pairing |
| `pairnet` (default) | Reconstructed graph, PairNet |

Use `--checkpoint` for another configuration-S checkpoint (PairNet is only valid for the BCFX-Net checkpoint of the same seed). `--classical` runs the training-free ridge-detector baseline.

### 📊 Count fibers

```bash
python scripts/06_count.py --input data/real/raw/p002_i01.jpg --out outputs/counting_example
```

`--input` may also be a folder. Uses `runs/config_c/bcfxnet_s{42,43,44}/best.pt` and the calibration in `results/counting/models/bcfxnet/`; switch the front end with `--backbone resunet` or `--backbone cfxnet`.

Outputs `counts.csv`, a complete `predictions.json` and centerline visualisations with, for each photograph:

- the integer count and the full count posterior
- the 90% posterior set
- the within-seed and between-seed variance
- the geometric evidence

<details>
<summary>More counting details</summary>
<br>

- The posteriors of the three seeds are averaged arithmetically; the temperature scaling of earlier experiments is not applied.
- The supported count range is 1–15. If no valid centerline is found, the count is left empty and the photograph is flagged for manual review.
- `--tau 0.8` sets the confidence threshold for review; the paper does not fix this threshold.
- Both inference scripts default to `--roi auto`. Photographs registered in `data/real/manifest.json` (matched by original path) use their recorded ROI; other photographs use the carrier-board cropping rule. Use `--roi none` for images that are already cropped.
- **Calibration used for each photograph.** A registered study photograph is counted with the calibration that excludes its own acquisition batch. A new photograph is counted with the deployment model fitted to all 64 photographs. A renamed or moved study photograph is treated as a new input, so use the registered original paths when checking the paper. The deployment model must not be used to report test accuracy on the study photographs.
</details>

### 🎯 Calibrate FiberCount on your own photographs

Run `06_count.py` to extract the evidence, then give a CSV of manual counts with columns `id,count,group` (`id` as in `predictions.json`, `group` = acquisition batch):

```bash
python scripts/07_calibrate_count.py --evidence outputs/new_photos/predictions.json --labels new_counts.csv --holdout-group batch_D --out outputs/new_calibration
python scripts/06_count.py --input new_photo.jpg --calibration outputs/new_calibration/calibration.json --out outputs/new_prediction
```

`--holdout-group` fits without that batch and predicts it; without it, only the deployment model is fitted. At least three photographs with valid evidence are needed. For leave-one-batch-out evaluation, exclude each batch in turn and never fit and evaluate on the same photograph.

---

## 🔁 Reproducing the paper

```bash
# Rebuild the segmentation, tracing and counting summaries from the saved per-image metrics
python scripts/04_report.py

# Recompute all count posteriors from the geometric evidence and per-fold calibration
python scripts/08_verify_counting.py

# Tests: weight compatibility, gradients, boundary handling and posterior checks (full suite needs local assets)
python -m unittest discover -s tests -v
```

`08_verify_counting.py` checks the 192 photograph posteriors of the three front ends, confirms that calibration and evaluation photographs do not overlap, and reproduces **61/64** (BCFX-Net), **56/64** (ResUNet) and **54/64** (CFX-Net). It does not retrain networks, refit the calibration or rerun inference.

The 64 counting photographs and the six manual count revisions are listed in `configs/count_scope.json`. This set was revised during the study and is not an independent external validation.

<details>
<summary><b>🏋️ Training from scratch</b></summary>
<br>

```bash
# Configuration S: render 4096/256/512 training/validation/test canvases and train
python scripts/01_prepare_data.py
python scripts/02_train.py --only bcfxnet_s42 --out runs/retrained_bcfxnet_s42

# Configuration C: separate 6144/256/512 canvases, endpoint labels and auxiliary losses
python -m cottoncross.config_c.synthgen --out data/config_c --workers 4
python -m cottoncross.config_c.trainer --config configs/config_c/bcfxnet_s42.json --synth data/config_c --out runs/retrained_c_bcfxnet_s42

# Evaluate the original S weights on the archived regenerated S corpus
python scripts/03_evaluate.py --only bcfxnet_s42 --data data/ablation_v1 --out results/recomputed_bcfxnet_s42
```

Synthetic backgrounds use only board tiles from the training-source photographs. The configuration-C renderer adds curl, short fibers, shared fiber segments and endpoint supervision. Original configurations and new outputs are kept separate, and scripts refuse to write into a non-empty output directory.

**PairNet:**

```bash
python scripts/tools/pairing_train.py extract --workers 4
python scripts/tools/pairing_train.py train
python scripts/tools/pairing_train.py select --workers 4
python scripts/tools/pairing_train.py test --workers 4
python scripts/tools/junction_graph_eval.py --split test --workers 4
```

New weights go to `runs/pairing_retrained/`, new metrics to `results/recomputed_junction_pairing/` and `results/recomputed_junction_graph/`; paper records are never overwritten. The current code fixes a boundary wrap-around in the instance labels, so newly trained or evaluated models differ from the original implementation in this respect.

If multiprocessing is unavailable (e.g. on some Windows set-ups), use `--workers 0`; the configuration-C renderer accepts it too.
</details>

---

## 🗺️ Paper-to-code map

| Path | Content |
|---|---|
| `cottoncross/models.py`, `synthgen.py`, `trainer.py` | Configuration-S networks, renderer and training |
| `cottoncross/junction_graph.py`, `pairing_model.py`, `tracing.py` | Junction reconstruction and PairNet tracing |
| `cottoncross/config_c/` | Configuration-C network, renderer, losses, training and inference |
| `cottoncross/counting/` | Counting evidence, probabilistic model and three-seed ensemble |
| `results/paper_cea/` | Module ablation, graph reconstruction and pairing results on the regenerated corpus |
| `results/counting/` | Counting evidence, batch calibrations and original per-photograph posteriors |
| `docs/implementation_provenance.json` | Files recovered from earlier local versions, with checksums |

[Implementation and reproduction notes](docs/PAPER_IMPLEMENTATION.md) list the exact parameters and known differences from the original runs. The original synthetic benchmark images of configuration S were not archived; the saved per-canvas results and the regenerated corpus are used separately, so the repository does not support a claim that every experiment has been reproduced from scratch.

---

## 📝 Citation

Citation details will be added when the paper is published.

## 📄 License

Code: MIT License (see [LICENSE](LICENSE)). Photographs, board tiles and reference counts: CC BY 4.0.
