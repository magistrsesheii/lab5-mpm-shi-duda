# Lab 5 — report-writing brief (handoff)

**Audience:** an agent writing the lab5 report from this repository. This file is a source document, not a report.
**Status:** code, notebook and results are final and committed (`aaba030`). This brief is untracked and must not be committed.
**Offline:** writing the report requires only this checkout — no SSH, network, GPU or the execution machine. Every figure, table and number is in `docs/`, `reports/`, `results/` and `notebooks/`. Only this brief and `docs/lab4-report.txt` are local-only (untracked); everything else is committed.
**Deliverable already produced:** `notebooks/lab5_xai.ipynb`, executed end-to-end on the GPU (22/22 code cells, 0 errors), with all outputs embedded.

The report itself must be written by the next agent; nothing in this repo is a report. The lab4 report (`docs/lab4-report.pdf`) is the formatting and style reference: Ukrainian, title page, TOC, numbered sections, tables and figures with captions, conclusion, references, appendix with commands. Lab5 continues its section numbering: lab4 used "Рис. 2.x" and "Таблиця 2.x"; lab5 can restart at 2.1 or continue at 3.1 — follow the department template used in lab4.

---

## 1. Assignment (lab5)

Translated from the task sheet:

**Topic:** evaluation and interpretation stage — performance evaluation, explainability (XAI), data-distribution drift and reliability limits of "black boxes".

**Goal:** learn to critically analyse the decisions of complex neural-network systems, interpret spatial anomaly maps, and assess the reliability and vulnerability of models in critical applications.

1. **Weight interpretability:** for the lab4 model, analyse the mathematical interpretability of the results.
2. **Specialised XAI for visual data:** apply explainability methods for visual images and localisation (Integrated Gradients, Grad-CAM for the backbone, etc.); build attention maps / heatmaps.
3. **Adequacy check:** evaluate the stability and quality of explanations (e.g. perturbation analysis — removal/noising of the most important patches, checking the change in reconstruction error).
4. **Edge cases:** analyse false positives / false negatives on a dynamic or heterogeneous background; identify physical/structural causes why the model "missed" an object or read a change in lighting/texture as an anomaly.
5. **Scientific report:** detailed analysis with recommendations on the suitability of the method for deployment on edge devices in real time.

The user explicitly requested code + an executed notebook, **not** a separate report — so the report is the next agent's task. All five items are implemented.

---

## 2. Repository and environment

| Item | Value |
|---|---|
| Local repo | `/home/tea/repos/lab5-mpm-shi-duda` |
| Execution copy (history only) | `aduda@bazzite:~/Documents/University/KosarevychRostyslavViktorovych/lab5` — not needed to write the report |
| Git history | `7d3b656` base (lab4 pipeline) → `c9acc70` lab5 → `aaba030` review fixes |
| Python | 3.12, `uv` 0.13.1 |
| PyTorch | 2.14.1 + CUDA 12.6 |
| GPU | NVIDIA GeForce GTX 1060 6 GB (the same card as lab4) |
| CPU / RAM | 12 threads / 15 GB |
| Data (execution only) | symlink `lab5/data -> ../lab3/data` on the execution machine; **not** in this checkout and not needed for the report |
| Checkpoints (execution only) | `feature_ae_best.pt`, `cae_best.pt`; **not** in this checkout and not needed for the report |
| Notebook kernel | `lab5` (venv registered with `ipykernel`) |

Reproduction (optional — only to re-run the notebook; **not required for the report**):

```bash
uv sync --group notebook
./scripts/setup_assets.sh          # links data, copies the two lab4 checkpoints
uv run jupyter nbconvert --to notebook --execute notebooks/lab5_xai.ipynb \
    --output lab5_xai.ipynb --ExecutePreprocessor.kernel_name=lab5
```

The data and checkpoints are not in this checkout, so a re-run needs the execution machine. The committed notebook already contains every output, and every number is also in section 6 of this brief.

`scripts/start_jupyter.sh` starts JupyterLab on `127.0.0.1:8889` with token `mcplab3`, which is what the OpenCode `jupyter` MCP entry expects. The notebook was driven through the Jupyter MCP server over an SSH tunnel; the final rerun used `nbconvert` with the same kernel.

### 2.1 Local assets (offline report writing)

Everything needed to write the report is in this checkout:

| Asset | Path | Contents |
|---|---|---|
| Executed notebook | `notebooks/lab5_xai.ipynb` | 2.7 MB, 41 cells, 22/22 code cells with outputs, 0 errors; figures and tables embedded |
| Lab5 result tables | `results/lab5/` | 17 CSV/JSON files (section 8) |
| Lab5 figures | `reports/figures/lab5/` | 8 PNG, fig17–fig24 |
| Lab4 figures (context) | `reports/figures/*.png` | 16 PNG, fig01–fig16 |
| Lab4 result tables | `results/*.csv|json` | 22 files incl. `final_metrics.csv`, `per_defect_metrics.csv`, `profile.csv` |
| Lab4 report | `docs/lab4-report.pdf` and `docs/lab4-report.txt` | PDF plus a text extraction for tools that cannot read PDFs |
| Lab4 decisions | `reports/decisions.md` | the lab4 reasoning and all lab4 numbers |
| This brief | `docs/lab5_report_brief.md` | local-only, untracked |

Quick verification:

```bash
ls results/lab5 | wc -l                # 17
ls reports/figures/lab5/*.png | wc -l  # 8
ls reports/figures/*.png | wc -l       # 16 (lab4)
python3 -c "import json; d=json.load(open('results/lab5/deployment.json')); print(d['cae']['fps_gpu'])"
```

The executed notebook is plain JSON; to read all text outputs without Jupyter or pandas:

```bash
python3 - <<'PY'
import json
nb = json.load(open("notebooks/lab5_xai.ipynb"))
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    out = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            out.append("".join(o["text"]))
        elif o.get("output_type") in ("execute_result", "display_data") and "text/plain" in o.get("data", {}):
            out.append("".join(o["data"]["text/plain"]))
    if out:
        print(f"--- cell {i}\n" + "".join(out))
PY
```

CSV files are small and can be read with `csv.DictReader`; the tables in section 6 of this brief are the authoritative, paste-ready version and do not need to be re-derived.

**Do not retrain anything.** The notebook loads the exact lab4 checkpoints and reproduces the lab4 test metrics (max absolute difference `3.5e-18` and `7e-9`, i.e. 0.0000 at four decimals).

---

## 3. Data

MVTec AD, category `screw`:

| Split | Count | Notes |
|---|---|---|
| Normal train | 320 | 272 fit / 48 validation, seed 0 (lab4 split) |
| Normal test | 41 | never used for fitting |
| Anomalous test | 119 | 5 defect types, pixel masks |
| manipulated_front | 24 | shape change at the tip |
| scratch_head | 24 | small scratch on the head |
| scratch_neck | 25 | scratch on the neck |
| thread_side | 23 | defect on the thread side |
| thread_top | 23 | defect on the thread top |

Preprocessing (as in lab4): images resized 1024→256 with bilinear interpolation; masks nearest-neighbour, binarised at 0.5. Mean mask area ≈ 0.34 % of the image; masks cover 0.15–0.66 % per image. All 119 anomalous images have a non-empty mask, so every attribution metric is averaged over the same 119 images.

Score definition in both models: overlapping patch maps are averaged per pixel; the image score is the mean of the **top 1 %** of the assembled map.

---

## 4. Models (from lab4, unchanged)

### 4.1 Feature autoencoder

Frozen ImageNet ResNet-18 → 512-d feature per 64×64 patch, stride 32 (49 patches per image). Features standardised with train mean/std; MLP autoencoder 512→256→64→256→512 (ReLU, no dropout). Per-patch score = mean squared reconstruction error in standardised feature space. 296,000 trainable parameters; 11,176,512 frozen backbone parameters.

### 4.2 Convolutional autoencoder

Trained from scratch on 128×128 RGB patches, stride 64 (9 patches per image). Encoder: four stride-2 convolutions 3→32→64→128→32 with BatchNorm and LeakyReLU; decoder mirrors it with transposed convolutions and a sigmoid. Per-pixel squared reconstruction error is the anomaly map. 463,203 parameters.

### 4.3 Lab4 reference metrics (reproduced exactly)

| Model | image AUROC | image AUPR | image F1 (best) | pixel AUROC | pixel AUPR | pixel F1 |
|---|---|---|---|---|---|---|
| Feature AE | 0.8280 | 0.9302 | 0.8833 | 0.9141 | 0.0257 | 0.0752 |
| CAE | 0.9037 | 0.9640 | 0.9176 | 0.9115 | 0.0278 | 0.0657 |
| PaDiM (lab4) | 0.720 | 0.835 | 0.874 | 0.977 | 0.115 | 0.194 |
| PatchCore (lab4) | 0.947 | 0.981 | 0.934 | 0.988 | 0.329 | 0.370 |

Use PaDiM/PatchCore only as the lab4 comparison; they were not re-run in lab5.

---

## 5. Methods implemented (for the "Хід роботи" section)

Source: `src/anomaly_lab/xai.py`. All methods operate on the frozen checkpoints.

1. **Weight analysis** — SVD spectra, Frobenius/spectral norms, effective rank `exp(entropy)` (Roy–Vetterli), 99 %-energy rank, condition number; composite linear map `M = W4 W3 W2 W1` for the feature AE (upper bound on what the network can represent); latent variance, participation ratio, dimensions for 90 % variance; per-feature squared-error decomposition and the share carried by the top 10 dimensions; CAE first-layer filters, BatchNorm running statistics, latent-channel participation.
2. **Grad-CAM** — gradient of the per-patch feature-AE reconstruction error w.r.t. ResNet-18 activations; CAM computed per patch, upsampled to 64×64, assembled by overlap averaging, and **normalised once on the assembled image** (per-patch min-max was removed after review because it stretched flat background patches).
3. **Integrated Gradients (IG)** — for the CAE, target = mean of the top 1 % pixel errors of a patch; baseline = average normal patch; 24 Riemann steps; attribution = **absolute** channel-summed map (the signed map clipped at zero is near-degenerate as a ranking). Also implemented: IG in the 512-d feature space and IG through backbone+AE for pixels.
4. **SmoothGrad** — absolute input gradient of the same CAE target averaged over 24 Gaussian-noise draws (σ = 0.03). It has no baseline by construction; it explains the clean input, while IG explains the path from a normal reference.
5. **Attribution evaluation** — mask AUROC, pointing game (top 1 % attributed pixels inside the mask), energy (fraction of the mask covered by those pixels); paired bootstrap over 119 images (2000 draws) for method differences.
6. **Perturbation analysis** — patch-level deletion/insertion for the CAE where a deleted patch is replaced by the model's **own reconstruction** and the image is re-scored; the feature AE replaces patch features with the training mean and re-scores the AE; tile-level (16×16) deletion/insertion filled with the model reconstruction; random-order controls everywhere.
7. **Stability** — Spearman correlation of maps and score change under Gaussian noise σ=0.02, JPEG q=70, gamma 1.25, brightness 0.85.
8. **Parameter randomisation sanity check** — re-initialise the trained AE (Linear layers only), then the backbone (Conv/Linear only, BatchNorm statistics preserved); rank correlation of Grad-CAM with the original.
9. **Distribution shift** — 16 conditions applied to all 160 test images: gamma 0.6/1.4, brightness 0.75/1.25, contrast 0.6/1.4, noise 0.03, blur σ=2, JPEG 30, rotation 4°/8°/12° (border-colour fill), texture overlays (carpet, wood, 96×96 corner), and a **white-corner control** (white 96×96 square, no rotation). Metrics: image AUROC, best F1, F1 at the fixed lab4 calibrated threshold, FPR/recall at that threshold.
10. **Deployment measurements** — re-measured latency (GPU and CPU), FLOPs from lab4 profiling, checkpoint size, XAI overhead per image.

---

## 6. Results

Everything below is from `results/lab5/` and the executed notebook.

### 6.1 Weight interpretability (task 1)

Feature AE layer statistics (`results/lab5/weight_structure.json`):

| Layer | shape | Frobenius | spectral | effective rank | rank for 99 % energy | condition |
|---|---|---|---|---|---|---|
| encoder.0 | 256×512 | 18.470 | 4.422 | 221.5 | 227 | 17.63 |
| encoder.3 | 64×256 | 7.020 | 1.109 | 63.3 | 63 | 1.81 |
| decoder.0 | 256×64 | 11.655 | 2.390 | 62.8 | 63 | 2.33 |
| decoder.3 | 512×256 | 20.003 | 2.333 | 229.2 | 229 | 46.97 |
| **composite M** | 512×512 | 18.090 | 4.272 | **61.7** | **63** | 8.7×10¹⁰ |

The composite map is rank-64 by construction and effectively rank 61.7: the bottleneck is fully used and the map is numerically singular (condition number ~10¹¹). The encoder/decoder layers alone are well conditioned (2–47).

Latent space and score decomposition:

- Latent participation ratio: **54.0 / 64** on normal patches, **55.4 / 64** on defect patches.
- Dimensions for 90 % of latent variance: **53** (normal), **54** (defect) → no collapsed or dead latent directions.
- Share of the anomaly score in its 10 largest feature dimensions: **0.253 mean**, **0.352 at the 95th percentile** → the detector is not driven by a handful of feature directions.
- Top error dimensions: `[92, 434, 35, 16, 191, 251, 387, 105, 342, 110]` (indices in the 512-d ResNet-18 feature; no semantic names).

CAE:

- First-layer filter norms: 0.480–0.671 (all filters active; the 4×4 RGB filters look like colour/noise patterns, not interpretable edge detectors — see fig17).
- First BatchNorm: mean |running mean| = 0.406, running variance 0.0028–0.0796.
- Latent participation ratio: **20.4 / 32** normal, **19.7 / 32** defect; mean |activation| 1.327 vs 1.188; channel variance 2.342 vs 1.571.

Interpretation for the report: the feature AE’s trained head is a full-rank-but-bottlenecked re-projection of pretrained features, with no dead capacity; the CAE’s filters are opaque, so weight-level interpretation is only meaningful for the MLP head, not for the convolutional model.

### 6.2 Visual XAI (task 2)

Overall attribution quality over 119 anomalous images (`results/lab5/attribution_summary.csv`, `attribution_metrics.csv`):

| Method | mask AUROC | pointing (top 1 %) | energy (mask covered) |
|---|---|---|---|
| SmoothGrad (CAE) | **0.948** | 0.052 | 0.158 |
| Grad-CAM layer3 | 0.933 | 0.086 | 0.247 |
| IG (CAE, absolute) | 0.924 | 0.036 | 0.107 |
| CAE anomaly map | 0.910 | 0.053 | 0.156 |
| Feature anomaly map | 0.907 | 0.034 | 0.116 |

Paired bootstrap (`results/lab5/attribution_bootstrap.csv`, n = 119):

| Comparison | mean Δ | 95 % CI |
|---|---|---|
| SmoothGrad − CAE map | +0.0385 | [0.0351, 0.0423] |
| Grad-CAM layer3 − CAE map | +0.0230 | [0.0021, 0.0400] |
| IG − CAE map | +0.0147 | [0.0094, 0.0200] |
| CAE map − feature map | +0.0030 | [−0.0106, 0.0183] |

Per-defect mask AUROC (`attribution_summary.csv`):

| Method | manipulated_front | scratch_head | scratch_neck | thread_side | thread_top |
|---|---|---|---|---|---|
| Feature map | 0.886 | **0.977** | 0.960 | 0.798 | 0.905 |
| CAE map | 0.890 | 0.908 | 0.923 | 0.902 | 0.924 |
| Grad-CAM layer3 | 0.891 | 0.944 | **0.969** | 0.894 | **0.964** |
| IG (CAE) | 0.901 | 0.934 | 0.928 | 0.928 | 0.931 |
| SmoothGrad (CAE) | **0.943** | 0.959 | 0.953 | **0.931** | 0.953 |

Grad-CAM layer ablation over all 119 images (`gradcam_layer_ablation.csv`):

| Layer | mask AUROC | pointing | energy |
|---|---|---|---|
| layer2 | 0.890 | 0.084 | 0.297 |
| layer3 | **0.933** | 0.086 | 0.247 |
| layer4 | 0.909 | 0.038 | 0.124 |

Key points for the text:

- Absolute IG is competitive (0.924); the earlier low IG number (0.62) was an artefact of clipping the signed attribution at zero and must not be quoted.
- The two raw maps and the gradient methods are all in a 0.04 band; the raw map is within 0.04 of the best method and is free, which is why it remains the operator-facing heatmap.
- No method dominates per defect: Grad-CAM wins on `scratch_neck` and `thread_top`, SmoothGrad on `manipulated_front` and `thread_side`, the feature map on `scratch_head`.
- Grad-CAM layer3 is the best single layer; layer4 halves the energy inside the mask (0.124 vs 0.247) and its pointing game drops to 0.038, still above the ~0.003 chance level but far below layer3 (0.086).

### 6.3 Adequacy of explanations (task 3)

Patch-level deletion for the CAE (30 images; a patch is replaced by the model reconstruction and the image is re-scored; lower deletion AUC = more faithful; `perturbation_patch.csv`):

| Ranking | deletion AUC | deletion at 20 % | insertion AUC |
|---|---|---|---|
| Anomaly map, top | 0.0054 | 0.0054 | 0.0042 |
| IG, top | 0.0054 | 0.0054 | 0.0041 |
| SmoothGrad, top | 0.0053 | 0.0054 | 0.0039 |
| Random order | 0.0066 | 0.0068 | 0.0026 |

Feature AE, patch-feature deletion (top vs random): AUC **0.2406 vs 0.6115** (same model/scale; the numbers are not comparable to the CAE scale).

Tile-level deletion/insertion, 15 images, reconstruction fill, 16×16 tiles (`perturbation_tiles.csv`; start score 0.00836):

| Ranking | deletion AUC | insertion AUC | score at 10 % deletion |
|---|---|---|---|
| Anomaly map, top | 0.0026 | 0.0075 | 0.0028 |
| IG, top | 0.0027 | 0.0074 | 0.0029 |
| SmoothGrad, top | 0.0027 | 0.0075 | 0.0029 |
| Random order | 0.0076 | 0.0028 | 0.0079 |

So top-ranked removal drops the score from 0.0084 to 0.0028 (a 3× reduction) while random removal barely moves it; insertion behaves symmetrically. All three rankings agree because they select the same hottest patch/tile; this is a limitation to state.

Stability (10 images, mean Spearman; `stability.csv`):

| Transform | Grad-CAM | CAE map | Feature map | CAE score Δ |
|---|---|---|---|---|
| brightness 0.85 | 0.837 | 0.580 | 0.987 | −0.0022 |
| gamma 1.25 | 0.909 | 0.863 | 0.991 | +0.0002 |
| JPEG 70 | 0.700 | 0.606 | 0.957 | −0.0001 |
| noise σ=0.02 | 0.548 | **0.266** | 0.930 | +0.0009 |

Parameter randomisation (`sanity_check.json`):

| Randomised part | Grad-CAM rank correlation with original |
|---|---|
| Trained autoencoder (Linear weights) | **0.781** |
| Frozen ResNet-18 backbone (Conv/Linear, BN kept) | **−0.022** |

Interpretation: the spatial explanation is produced almost entirely by the frozen pretrained backbone; the trained AE only re-weights a 512-d code. The CAE heatmap is stable to photometric changes but not to sensor noise; the feature map is the stable one.

### 6.4 Edge cases (task 4)

Errors at the two thresholds (`errors.csv`; the best-F1 threshold is an oracle fitted on the same test images, the 99 % threshold uses only the 48 validation normals):

| Model | Threshold | False negatives | False positives |
|---|---|---|---|
| Feature AE | best F1 (0.3495) | 13 | 15 |
| Feature AE | calibrated 99 % (0.5304) | **88** | **2** |
| CAE | best F1 (0.00676) | 2 | 19 |
| CAE | calibrated 99 % (0.01182) | **119** | **0** |

Per-defect detection at the calibrated threshold (`detection_by_defect.csv`):

| Defect | Feature AE | CAE |
|---|---|---|
| manipulated_front | 0.083 | 0.000 |
| scratch_head | 0.417 | 0.000 |
| scratch_neck | 0.480 | 0.000 |
| thread_side | 0.087 | 0.000 |
| thread_top | 0.217 | 0.000 |

Mask area vs score among anomalies: Spearman **0.034** (feature) and **0.102** (CAE) → defect size explains almost nothing; failures are not simply small defects.

Normal-score shift (`normal_score_shift.json`):

| Model | validation mean | test-normal mean | max anomalous test score |
|---|---|---|---|
| Feature AE | 0.3547 | 0.3512 | 0.9749 |
| CAE | 0.00797 | **0.00664** | 0.01155 |

The CAE’s test normals score 17 % lower than validation normals, and its maximum anomalous score (0.01155) is below the validation 99th percentile (0.01182) → nothing is flagged. This is the structural calibration failure (raw reconstruction error follows the global appearance).

Distribution shift (image AUROC / F1 at the fixed lab4 threshold; full table `distribution_shift.csv`):

| Condition | CAE AUROC | Feature AUROC | CAE F1@thr | Feature F1@thr |
|---|---|---|---|---|
| original | 0.904 | 0.828 | 0.000 | 0.408 |
| gamma 0.6 | 0.972 | 0.777 | 0.126 | 0.626 |
| gamma 1.4 | 0.800 | 0.802 | 0.000 | 0.656 |
| brightness 0.75 | 0.656 | 0.752 | 0.000 | 0.405 |
| brightness 1.25 | 1.000 | 0.958 | 0.881 | 0.895 |
| contrast 0.6 | 0.984 | 0.750 | 0.000 | 0.631 |
| contrast 1.4 | 0.774 | 0.812 | 0.853 | 0.882 |
| noise 0.03 | 0.908 | 0.497 | 0.211 | 0.859 |
| blur 2 | 0.805 | 0.535 | 0.000 | 0.845 |
| JPEG 30 | 0.878 | 0.647 | 0.000 | 0.860 |
| rotate 4° | 0.892 | 0.653 | 0.000 | 0.458 |
| rotate 8° | 0.901 | 0.662 | 0.000 | 0.537 |
| rotate 12° | 0.907 | 0.652 | 0.000 | 0.606 |
| texture carpet | 0.893 | 0.482 | 0.853 | 0.853 |
| texture wood | 0.902 | 0.464 | 0.853 | 0.853 |
| **white corner** | **0.397** | **0.486** | 0.853 | 0.853 |

Key points:

- **Rotation with a realistic border-colour fill leaves the CAE stable (0.89–0.91) but costs the feature model ~0.17 AUROC (0.828 → 0.65).** An earlier white-filled rotation produced AUROC 0.0 for the CAE; the white-corner control (0.40/0.49) shows that was a fill artefact and must not be reported as pose sensitivity.
- Photometric shift is the CAE’s weakness (its score level moves, so the fixed threshold fails); texture overlays are the feature model’s weakness (0.46–0.48).
- The CAE’s “F1 = 0.853” under texture/white corner means everything is flagged (FPR = 1.0), not that it works.

### 6.5 Deployment (task 5)

`deployment.csv` / `deployment.json` (GTX 1060 6 GB; FLOPs from lab4 profiling):

| Model | trainable / frozen params | GFLOP/image | GPU ms (FPS) | CPU ms (FPS) | checkpoint |
|---|---|---|---|---|---|
| Feature AE | 296,000 / 11,176,512 | 14.54 | 10.99 (91) | 32.7 (30.6) | 1.19 MB |
| CAE | 463,203 / 0 | 2.79 | 3.56 (281) | 6.71 (143) | 1.87 MB |

XAI overhead per 256×256 image (GPU): Grad-CAM **44 ms**, IG **160 ms**, SmoothGrad **154 ms**. The CAE’s anomaly map is the explanation and costs nothing extra.

Recommendation for the report: CAE is the edge default (3× faster, no backbone, free explanation), but it needs (a) a calibration set from the deployment camera and (b) denoising or noise augmentation (map Spearman 0.27 at σ=0.02). The feature model is the more stable explainer and is robust to photometrics, but it is pose-sensitive (0.65 at 8°) and its explanation is dominated by the frozen backbone. Both are Jetson-class in size; the bottleneck is calibration/operating conditions, not compute. Neither is reliable for pixel-level cropping: pixel AUPR is 0.03 vs 0.33 for PatchCore.

---

## 7. Figures generated (lab5)

All are in `reports/figures/lab5/`, generated by the notebook and embedded in it. File names use lab4’s continuing numbering (17–24); the report can renumber them.

| File | Notebook cell | Size | Content | Suggested caption (UK) |
|---|---|---|---|---|
| `lab5_fig17_weight_structure.png` | 10 | 146 KB | (a) singular-value spectra of the composite map and two layers; (b) latent variance normal vs defect; (c) top-10 feature-dimension share of the score; (d) six CAE first-layer 4×4 filters | Будова ваг моделі на ознаках: спектри сингулярних чисел, використання латентного простору та частка десяти найбільших вимірів у оцінці; унизу — фільтри першого шару згорткового автокодувальника. |
| `lab5_fig18_attribution_grid.png` | 14 | 2.7 MB | 6 rows (5 defects + 1 normal) × 7 columns: input, input with GT mask contour, feature error map, CAE anomaly map, Grad-CAM layer3, IG (absolute), SmoothGrad | Карти пояснюваності для по одному зображенню кожного типу дефектів і нормального зображення. Стовпці: вхід, маска дефекту, карта помилки моделі на ознаках, карта аномальності згорткової моделі, Grad-CAM, Integrated Gradients і SmoothGrad. |
| `lab5_fig19_attribution_quality.png` | 18 | 89 KB | (a) mask AUROC per method per defect; (b) overall mean | Якість локалізації методів пояснюваності за типами дефектів (а) і в середньому на 119 зображеннях (б). |
| `lab5_fig20_perturbation_patches.png` | 22 | 144 KB | patch deletion and insertion curves, top vs random, 30 images | Видалення (а) і вставлення (б) найважливіших патчів для згорткового автокодувальника: порядок за картою аномальності, IG, SmoothGrad і випадковий. |
| `lab5_fig21_errors.png` | 30 | 419 KB | 2×4 grid: two FPs and two FNs per model at the calibrated threshold, with GT contours | Помилки першого та другого роду за каліброваного порогу: по два приклади для кожної моделі, зелений контур — маска дефекту. |
| `lab5_fig22_mask_area.png` | 31 | 123 KB | defect area (%) vs image score, coloured by defect type, one panel per model | Зв’язок площі маски дефекту з оцінкою аномальності для обох моделей. |
| `lab5_fig23_distribution_shift.png` | 34 | 124 KB | 16 conditions: (a) image AUROC, (b) F1 at the fixed lab4 threshold, (c) FPR on normals | Стійкість до зсуву розподілу: image AUROC, F1 за фіксованого порогу та частка хибних спрацьовувань для 16 умов. |
| `lab5_fig24_score_shift.png` | 36 | 60 KB | score histograms (validation normals, test normals, test anomalies) with the calibrated threshold | Розподіл оцінок нормальних і аномальних зображень та калібрувальний поріг 99-го перцентиля валідації. |

Notes for the report writer:

- `lab5_fig18` is 2.7 MB; downscale to ~150 dpi for the document.
- `lab5_fig23` has 16 x-labels at 90°; it is readable but may need a full-page portrait orientation.
- The notebook also displays the same figures inline plus all tables; screenshots are not needed.
- Lab4 figures remain in `reports/figures/` (`fig01`–`fig16`) and may be reused for context, e.g. `fig03_dataset_samples.png`, `fig09_score_distribution.png`, `fig11_model_comparison.png`, `fig15_calibration.png`, `fig16_cae_score_heatmaps.png`.
- Lab4 figures 1–16 are **not** part of lab5; cite them as the previous work if used.

---

## 8. Tables and files inventory

`results/lab5/`:

| File | Content |
|---|---|
| `reproduction_check.csv` | lab4 metrics recomputed from checkpoints, with max Δ |
| `weight_structure.json` | per-layer and composite SVD statistics |
| `attribution_metrics.csv` | one row per image × method (595 rows) |
| `attribution_summary.csv` | per method × defect means |
| `attribution_bootstrap.csv` | paired 95 % CIs for four comparisons |
| `gradcam_layer_ablation.csv` | layer2/3/4 on all 119 images |
| `perturbation_patch.csv` | CAE patch deletion/insertion and feature-AE deletion |
| `perturbation_tiles.csv` | 16×16 tile deletion/insertion |
| `stability.csv` | Spearman under four transforms |
| `sanity_check.json` | AE vs backbone randomisation correlations |
| `errors.csv` | every FP/FN at both thresholds, with score and margin |
| `detection_by_defect.csv` | detection rate and mean score per defect at the calibrated threshold |
| `mask_area_scores.csv` | mask area, score, detected flag per image |
| `distribution_shift.csv` | 16 conditions × 2 models × 5 metrics |
| `normal_score_shift.json` | validation/test normal means and max anomaly |
| `deployment.csv`, `deployment.json` | latency, FPS, FLOPs, parameters, XAI overhead |

Paste-ready Markdown tables for the report are the ones in section 6 above (weight statistics, attribution overall, bootstrap, per-defect, layer ablation, perturbation, stability, errors, detection, shift, deployment). The report writer can convert them to the document’s table style; keep the decimal precision as given (3–4 digits).

---

## 9. Decisions and discoveries

This section exists so the report can explain *why* each protocol was chosen, not only report the numbers.
Every item below is a decision already taken; the alternatives were tried or rejected and must not be
presented as open questions.

### 9.1 Protocol decisions

| Decision | Alternative considered / rejected | Reason | Effect on the numbers |
|---|---|---|---|
| Use the exact lab4 checkpoints, no retraining | retrain the two final configurations | lab5 interprets the lab4 models; retraining changes the object of study | reproduction Δ = 0.0000 |
| IG reported as the **absolute** channel-summed map | signed map clipped at zero | clipping leaves most pixels tied at zero and destroys the ranking | mask AUROC 0.62 → 0.92 |
| IG target = top-1 % per-patch pixel error | mean patch error | the mean is dominated by the whole patch and dilutes the defect | 0.52 → 0.70 on a sample |
| IG baseline = average normal patch | black or grey baseline | a normal reference keeps the integration path inside the data distribution | used for every IG result |
| SmoothGrad treated as a separate method, not an IG variant | describe it as "IG with noise" | it has no baseline; it averages gradients at the clean input | reported side by side |
| Grad-CAM normalised once on the assembled image | per-patch min-max | per-patch scaling stretches flat background patches to full range and dilutes the map | 0.86 → 0.93 |
| Grad-CAM default layer3; layer2/4 measured as an ablation | choose a layer per image | layer3 is best on all 119 images; per-image choice would need labels | 0.933 vs 0.890 / 0.909 |
| Patch deletion = replace the patch with the model's reconstruction and re-score | set the error map of deleted patches to zero | zeroing the score being explained is circular | now a real perturbation; numbers similar |
| Tile deletion = 16×16 tiles filled with the model reconstruction | single-pixel blur, or flat colour | a reconstruction fill creates no seam; single-pixel/blur edits raised the score | deletion AUC 0.0104 (above start 0.0084) → 0.0026 |
| Random-order control for every perturbation curve | only the top order | without a random baseline the drop cannot be attributed to faithfulness | top vs random separated everywhere |
| Rotation fill = per-image border median | pure white fill | white wedges are out of distribution and dominate the reconstruction error | CAE 0.00 → 0.89–0.91 |
| Add a white-corner control (no rotation) | trust the rotation result alone | isolates the fill effect from pose | 0.40 (CAE) / 0.49 (feature) |
| Randomisation resets only Conv/Linear; BatchNorm statistics kept | reset every module with `reset_parameters()` | resetting BN in eval mode silently breaks normalisation | AE 0.653 → 0.781; backbone 0.007 → −0.022 |
| Bootstrap keyed on the full image path | key on the file name | `000.png` exists in every defect folder, so the file name joins different images | n = 25 → n = 119 |
| Best-F1 threshold recomputed from the current scores and labelled "oracle" | reuse the stored lab4 threshold | one image sits on the threshold and flips a count between runs | CAE 3 → 2 false negatives, consistent with F1 |
| No cross-model comparison of deletion AUC | compare CAE and feature-AE AUC directly | the two score scales differ by two orders of magnitude | compare top vs random within each model |
| Lab4 anomalib scores reused as reference only; PaDiM/PatchCore not re-run | re-run anomalib in lab5 | lab5 interprets the two lab4 models; the baselines were already measured | comparison only in the final table |
| Fixed sample sizes: 30 images for patch perturbation, 15 for tiles, 10 for stability/randomisation | all 119 images everywhere | runtime budget; the effects are large enough on these samples | state the sample size in the captions |

### 9.2 Discoveries worth stating in the report

1. **The explanation comes from the frozen backbone, not the trained head.** Randomising the AE changes
   Grad-CAM only to ρ = 0.78; randomising the backbone destroys it (ρ = −0.02). The AE re-weights a
   512-d code; the CAM lives in the backbone.
2. **Clipping the IG map at zero was the whole difference between "weak" and "competitive" IG.** The
   aggregation choice matters more than the attribution method here.
3. **The feature map highlights the object outline, not the defect.** In fig18 the hottest regions sit on
   the boundary/background around the screw; this explains the gap between pixel AUROC (0.91) and pixel
   AUPR (0.026) and is a structural property of feature-space reconstruction error.
4. **The CAE score level shifts by 17 % between validation and test normals.** That is why 0/119 defects
   are detected at the 99th-percentile threshold; it is a calibration failure, not a ranking failure
   (the CAE still has 0.904 image AUROC).
5. **The rotation "catastrophe" was a fill artefact.** With a border-colour fill the CAE is stable
   (0.89–0.91) and only the feature model loses ~0.17 AUROC. The white-corner control reproduces the old
   collapse (0.40/0.49), which proves the cause.
6. **Noise destroys the CAE heatmap but not the feature heatmap** (ρ = 0.27 vs 0.93 at σ = 0.02), although
   the CAE image AUROC is barely affected (0.908). Explanation stability and detection stability are
   different properties.
7. **Texture overlays hurt the feature model; photometric shifts hurt the CAE.** The two failure modes are
   complementary.
8. **Defect size does not explain the errors.** Spearman(area, score) is 0.03 (feature) and 0.10 (CAE);
   failures are structural/pose-related, not small-defect-related.
9. **The per-defect ranking of XAI methods is not uniform.** Grad-CAM wins on scratch_neck/thread_top,
   SmoothGrad on manipulated_front/thread_side, the feature map on scratch_head. A single "best method"
   statement is wrong.
10. **All three attribution rankings select the same hottest patch**, so the perturbation test separates
    top from random but cannot rank the methods. This is a negative result and should be stated as such.
11. **The two raw maps are statistically indistinguishable** (+0.003, CI [−0.011, 0.018]); the gradient
    methods are slightly but significantly above the CAE map (SmoothGrad +0.038, IG +0.015,
    Grad-CAM +0.023).
12. **The weight analysis explains the architecture, not the anomalies.** The composite map is exactly
    rank 64 (condition ~10¹¹), the latent uses 54/64 dimensions, and the top-10 feature dimensions carry
    only 25 % of the score; the CAE filters are not interpretable.
13. **The CAE is the edge choice but the feature model is the stable explainer.** 281 vs 91 FPS,
    2.8 vs 14.5 GFLOP, free vs 44 ms explanation; but the CAE map is noise-fragile and the feature model
    is pose-fragile.

### 9.3 Corrections made after the internal review

The first executed version had several protocol errors. The report must use the "final" column only.

| Item | First version | Final version | Why it changed |
|---|---|---|---|
| IG (CAE) mask AUROC | 0.627 | 0.924 | signed map clipped at zero |
| Grad-CAM mask AUROC | 0.862 | 0.933 | per-patch normalisation |
| Layer ablation | layer2 0.799 / layer3 0.929 / layer4 0.637 (10 images) | 0.890 / 0.933 / 0.909 (119 images) | sample size + normalisation |
| CAE under rotation 4/8/12° | 0.000 / 0.000 / 0.000 | 0.892 / 0.901 / 0.907 | white fill replaced by border fill |
| CAE white-corner control | not measured | 0.397 | added to isolate the fill |
| Randomisation | AE 0.653 / backbone 0.007 | AE 0.781 / backbone −0.022 | BatchNorm statistics kept |
| Bootstrap n | 25 | 119 | file-name collisions |
| Best-F1 false negatives (CAE) | 3 | 2 | threshold recomputed |
| Tile deletion | AUC 0.0104, above start 0.0084 | AUC 0.0026, below start | reconstruction fill instead of flat colour |
| Patch insertion (CAE) | ~0.0001 (post-replacement errors) | 0.0039–0.0042 | insert the original patch error |

## 10. Claims that are supported vs not

**Supported:**

- The checkpoints reproduce lab4 exactly (Δ = 0.0000).
- All five attribution methods are well above chance; SmoothGrad is the best (0.948) and the raw maps are within 0.04.
- The gradient methods add localisation information over the raw CAE map (bootstrap CIs exclude zero for SmoothGrad, IG, Grad-CAM).
- Removing the top-attributed patches/tiles lowers the score 3× more than random removal → the explanations are faithful.
- The explanation is dominated by the frozen backbone, not by the trained AE (0.78 vs −0.02 under randomisation).
- The CAE cannot be operated at the validation 99 % threshold without recalibration (0/119 detected).
- The feature model is stable to photometric changes; the CAE is not stable to sensor noise.
- Rotation with a realistic fill is a moderate problem for the feature model and not for the CAE.
- The CAE is 3× faster and cheaper than the feature model; XAI costs 44–160 ms per image.

**Not supported / do not overclaim:**

- “IG is the weakest method” — false with absolute attribution (0.924 vs 0.910 for the map).
- “The CAE collapses under rotation” — false; that was a white-fill artefact. The white-corner control isolates the fill effect.
- “The attribution ranking is stable to photometric change” — only the feature map is; the CAE map is 0.27 under noise.
- “Deleting patches separates the methods” — all three rankings pick the same top patch; the separation is top vs random, not method vs method.
- “The CAE works under texture/white corner” — F1 0.853 there means FPR = 1.0.
- Any difference below ~0.02 mask AUROC or ~0.03 image AUROC should be called noise (single category, single seed; Hanley–McNeil SE ≈ 0.032 for image AUROC).
- The best-F1 threshold is an oracle fitted on the evaluated test set; the deployable number is the 99 % validation threshold.
- The CAE patch selection was made on the test metric in lab4; the 0.904 is mildly optimistic.

**Known limitations to state:**

- One category (`screw`), one seed (lab4 final models).
- Images are resized 1024→256; small defects lose pixels. This is the main reason pixel AUPR is ~0.03 vs 0.33 for PatchCore.
- XAI metrics use the 256×256 maps; the feature map has 32-px blocks and the CAE map is smoother.
- The white-corner/rotation controls are synthetic; real camera pose/lighting may differ.
- The attribution sample for perturbation is 30 images (6 per defect) and for tiles 15 images.
- No CI on the shift metrics (single test set).
- The review corrections changed the headline attribution ranking; do not use any older numbers from the conversation/history.

---

## 11. Suggested report structure

Mirror the lab4 report:

1. **Титульна сторінка + зміст** (same template as lab4).
2. **1. Завдання** — the five items (section 1 of this brief).
3. **2. Хід роботи**
   - 2.1. Дані та моделі (section 3–4; reproduction table 6.1).
   - 2.2. Методи інтерпретації (section 5; formulas for effective rank, IG, Grad-CAM, deletion/insertion).
   - 2.3. Аналіз ваг (fig17; tables 6.1; composite rank, latent use, CAE filters).
   - 2.4. Візуальна пояснюваність (fig18, fig19; tables overall + per-defect + bootstrap + layer ablation).
   - 2.5. Адекватність пояснень (fig20; patch and tile tables; stability; randomisation).
   - 2.6. Граничні випадки (fig21, fig22, fig23, fig24; error table, detection table, shift table).
   - 2.7. Розгортання на edge-пристроях (deployment table; recommendation).
   - 2.8. Обмеження та обговорення (section 10).
4. **3. Висновок** — 3–5 paragraphs: the model is accurate at image level but not at pixel level; the explanation is faithful but backbone-driven; calibration and noise are the deployment blockers; CAE for speed, feature model for stability.
5. **4. Список джерел** — MVTec AD (Bergmann et al., CVPR 2019), PaDiM (Defard et al., ICPR 2021), PatchCore (Roth et al., CVPR 2022), Grad-CAM (Selvaraju et al., ICCV 2017), Integrated Gradients (Sundararajan et al., ICML 2017), SmoothGrad (Smilkov et al., 2017), anomalib, and the lab4 report/repo.
6. **Додаток А. Команди для відтворення** — `uv sync --group notebook`, `scripts/setup_assets.sh`, the nbconvert command, `scripts/start_jupyter.sh`.
7. **Додаток Б (optional).** Full result tables from `results/lab5/`.

Figure numbering suggestion: in the report use `Рис. 2.1` … `Рис. 2.8` mapped to lab5 fig17–24 in the order of section 7, and `Таблиця 2.1` … for the tables in section 6. Keep the lab4 numbering only if the department asks to continue it.

---

## 12. Scope of the delivered analysis

The report should describe exactly the analyses in sections 5–6. This is a completed evaluation, not a
research plan.

What the work covers:

- interpretation of the two existing lab4 models on MVTec AD screw;
- five explainability methods, their quantitative comparison and a perturbation-based adequacy check;
- a controlled shift study and deployment-cost measurements on the lab4 GPU.

What it does not cover — state these only as boundaries if the report needs them, not as proposals:

- no retraining, no new architecture, no hyperparameter search;
- one category (`screw`) and one seed (the lab4 final models);
- images are resized to 256×256;
- the shift conditions are synthetic transforms of the test set, not a new camera dataset;
- latency is measured on a desktop GTX 1060, not on an embedded board.

The report must **not** contain a "future work", "further research" or "next steps" section. The
assignment's report item is covered by the deployment recommendation in section 6.5 and the limitations
in section 10. If the department template demands a closing subsection, use "Обмеження" (limitations),
not proposals.

## 13. File map

```
lab5-mpm-shi-duda/
  notebooks/lab5_xai.ipynb          executed notebook (main deliverable)
  src/anomaly_lab/xai.py            all lab5 methods
  src/anomaly_lab/                  lab4 pipeline, unchanged
  results/lab5/                     tables and JSON listed in section 8
  reports/figures/lab5/             fig17–fig24
  reports/figures/                  lab4 fig01–fig16 (context)
  docs/lab4-report.pdf              lab4 report (template/style reference)
  docs/lab4-report.txt              text extraction of the same PDF (local-only)
  docs/lab5_report_brief.md         this brief (local-only, untracked)
  docs/                             put the finished lab5 report here
  scripts/setup_assets.sh           data symlink + checkpoints
  scripts/start_jupyter.sh          JupyterLab for the MCP server
  README.md                         setup and layout
```

The report should be written to `docs/` (e.g. `docs/lab5-report.docx`), following the lab4 name convention `Дуда Артем КНСШ-13 лаб5 МПМШІ`.
