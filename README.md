# CottonCross

**Synthetic geometric supervision for segmenting, tracing and counting natural fibers in smartphone images**

This repository accompanies the paper of the same title by Junchi Jiang and Rong Yin (North Carolina State University), submitted to *Computers and Electronics in Agriculture*. The code is organised around the [paper (preprint PDF)](paper/CottonCross_preprint.pdf) and implements BCFX-Net, the ResUNet and CFX-Net baselines, junction-aware graph reconstruction, PairNet and FiberCount.

> **Two configurations, two sets of weights.** Segmentation and tracing use configuration S (18 output channels); counting uses the separate configuration C (19 channels, with an additional endpoint map). The weights of the two configurations are not interchangeable.

The repository supports two complete inference pipelines (segmentation + tracing, and counting) and keeps the original experiment records of the paper.

## Installation and assets

Run from the repository root (Python 3.10 or later; the paper used PyTorch 2.6):

```bash
python -m pip install -e .
python scripts/tools/check_assets.py --group s pairnet c
```

Inference runs on CPU or CUDA; training should use CUDA.

Code, configurations and numerical records are tracked in git. Photographs, synthetic images and `.pt` weights are excluded from git and are distributed separately; unpack them so that the original directory structure is preserved.

| Asset | Download |
|---|---|
| Trained weights (configurations S and C, PairNet) | GitHub Release `v1.0.0` — *link to be added* |
| Photographs, board tiles, synthetic corpora | Zenodo, DOI *to be added* |

The [asset manifest](docs/assets.json) lists the size and SHA-256 checksum of every asset, and `check_assets.py` reports any file that is missing or does not match.

## Segmentation and tracing

```bash
python scripts/05_segment.py --input data/real/raw/p002_i01.jpg --out outputs/tracing_example
```

By default the script loads `runs/bcfxnet_s42/best.pt` and the PairNet trained for the same seed, then runs segmentation, junction reconstruction and port pairing. It writes `mask.png`, `centerline.png`, `overlay.png`, `tracks.json` and `metadata.json`. Track coordinates are relative to the cropped ROI; the offset in the original photograph is stored in `roi_xyxy`.

The `--tracing` option selects the tracing configuration evaluated in the paper:

| Option | Paper configuration |
|---|---|
| `--tracing basic` | Base graph, geometric pairing |
| `--tracing reconstructed` | Reconstructed graph, geometric pairing |
| `--tracing pairnet` (default) | Reconstructed graph, PairNet |

Use `--checkpoint` to load another configuration-S checkpoint. A PairNet model is only valid for the BCFX-Net checkpoint of the same seed. `--classical` runs the training-free ridge-detector baseline.

## Counting with FiberCount

```bash
python scripts/06_count.py --input data/real/raw/p002_i01.jpg --out outputs/counting_example
```

`--input` may also be a directory of images. By default the script uses `runs/config_c/bcfxnet_s{42,43,44}/best.pt` and the calibrated parameters in `results/counting/models/bcfxnet/`. Use `--backbone resunet` or `--backbone cfxnet` to switch the front end.

The script writes `counts.csv`, a complete `predictions.json` and centerline visualisations. For each photograph these contain the integer count, the count posterior, the 90% posterior set, the within-seed and between-seed variance and the geometric evidence. The posteriors of the three seeds are averaged arithmetically; the temperature scaling of earlier experiments is not applied. The supported count range is 1–15. If no valid centerline is found, the count is left empty and the photograph is flagged for manual review. `--tau 0.8` sets the confidence threshold for review; the paper does not fix this threshold.

Both inference scripts default to `--roi auto`. Photographs registered in `data/real/manifest.json` (matched by their original path) use their recorded ROI; other photographs use the carrier-board cropping rule. Use `--roi none` for images that are already cropped.

**Calibration used for each photograph.** A registered study photograph is automatically counted with the calibration that excludes its own acquisition batch. A new photograph is counted with the deployment model fitted to all 64 photographs. If a study photograph is renamed or moved, it is treated as a new input, so always use the registered original paths when checking the paper. The deployment model must not be used to report test accuracy on the study photographs.

## Calibrating FiberCount on new photographs

First run `06_count.py` to extract the geometric evidence of the three seeds. Then provide a CSV of manual counts with the columns `id,count,group`, where `id` is the photograph identifier in `predictions.json` and `group` is the acquisition batch.

```bash
python scripts/07_calibrate_count.py --evidence outputs/new_photos/predictions.json --labels new_counts.csv --holdout-group batch_D --out outputs/new_calibration
python scripts/06_count.py --input new_photo.jpg --calibration outputs/new_calibration/calibration.json --out outputs/new_prediction
```

`--holdout-group` fits the model without the given batch and writes predictions for that batch. Without it, only the deployment model is fitted and no test accuracy is reported. At least three calibration photographs with valid evidence are required. For leave-one-batch-out evaluation, exclude each batch in turn; never fit and evaluate on the same photograph.

## Reproducing the paper results

```bash
# Rebuild the segmentation, tracing and counting summaries from the saved per-image metrics
python scripts/04_report.py

# Recompute all count posteriors from the geometric evidence and the per-fold calibration parameters
python scripts/08_verify_counting.py

# Tests: weight compatibility, gradients, boundary handling and posterior checks (the full suite needs the local assets)
python -m unittest discover -s tests -v
```

`08_verify_counting.py` checks the 192 photograph posteriors of the three front ends and confirms that calibration and evaluation photographs do not overlap. It reproduces 61/64 correct counts for BCFX-Net, 56/64 for ResUNet and 54/64 for CFX-Net. It does not retrain the networks, refit the calibration or rerun image inference.

The 64 counting photographs and the six manual count revisions are listed in `configs/count_scope.json`. This set was revised during the study and is not an independent external validation.

## Training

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

Synthetic backgrounds use only board tiles from the training-source photographs. The configuration-C renderer adds curl, short fibers, shared fiber segments and endpoint supervision. Original configurations and new outputs are stored separately, and training and inference refuse to write into a non-empty output directory.

Training and evaluating a new PairNet:

```bash
python scripts/tools/pairing_train.py extract --workers 4
python scripts/tools/pairing_train.py train
python scripts/tools/pairing_train.py select --workers 4
python scripts/tools/pairing_train.py test --workers 4
python scripts/tools/junction_graph_eval.py --split test --workers 4
```

New PairNet weights are written to `runs/pairing_retrained/` and new metrics to `results/recomputed_junction_pairing/` and `results/recomputed_junction_graph/`; the paper records are never overwritten. The current code fixes a boundary wrap-around in the instance labels, so newly trained or evaluated models differ from the original implementation in this respect.

If multiprocessing is not available (for example on some Windows set-ups), set `--workers 0` to use in-process workers. The configuration-C renderer also accepts `--workers 0`.

## Paper-to-code map

| Path | Content |
|---|---|
| `cottoncross/models.py`, `synthgen.py`, `trainer.py` | Configuration-S networks, renderer and training |
| `cottoncross/junction_graph.py`, `pairing_model.py`, `tracing.py` | Junction reconstruction and PairNet tracing |
| `cottoncross/config_c/` | Configuration-C network, renderer, losses, training and inference |
| `cottoncross/counting/` | Counting evidence, probabilistic model and three-seed ensemble |
| `results/paper_cea/` | Module ablation, graph reconstruction and pairing results on the regenerated corpus |
| `results/counting/` | Counting evidence, batch calibrations and original per-photograph posteriors |
| `docs/implementation_provenance.json` | Files recovered from earlier local versions, with checksums |

[Implementation and reproduction notes](docs/PAPER_IMPLEMENTATION.md) list the exact parameters and the known differences from the original runs. In particular, the original synthetic benchmark images of configuration S were not archived; the saved per-canvas results and the regenerated corpus are used separately. The repository therefore does not support a claim that every experiment in the paper has been reproduced from scratch.

## Citation



## License

Code: MIT License (see [LICENSE](LICENSE)). Photographs, board tiles and reference counts: CC BY 4.0.
#   S y n F i b e r  
 