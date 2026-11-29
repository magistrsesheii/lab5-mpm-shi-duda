# lab5-anomaly-xai

Laboratory work 5: performance evaluation and interpretation of the lab4 anomaly detectors —
weight-level interpretability, visual XAI (Grad-CAM, Integrated Gradients, SmoothGrad),
perturbation-based adequacy checks, false-positive / false-negative analysis under distribution
shift, and an edge-deployment summary.

The models and the dataset are the ones from lab4: MVTec AD `screw`, a patch feature autoencoder
(frozen ResNet-18 + MLP) and a convolutional patch autoencoder. No model is retrained here; the
notebook reads the two lab4 checkpoints and first reproduces the lab4 test metrics.

The deliverable is the executed notebook `notebooks/lab5_xai.ipynb`. There is no separate report.

## Setup

```bash
uv sync --group notebook
./scripts/setup_assets.sh          # links data, copies the two lab4 checkpoints
```

`setup_assets.sh` expects the lab4 working directory at `../lab3` (override with `LAB4_DIR=...`).
The PyTorch index in `pyproject.toml` is the CUDA 12.6 wheel index, matching lab4. On a CPU-only
machine replace it with the CPU index (`https://download.pytorch.org/whl/cpu`).

### Jupyter and the MCP server

```bash
./scripts/start_jupyter.sh
```

The script starts JupyterLab on `127.0.0.1:8889` with the token `mcplab3`, which is what the
`jupyter` entry in the OpenCode MCP configuration expects. When the notebook runs on another
machine, forward the port (`ssh -N -L 8889:127.0.0.1:8889 user@host`) so the MCP server connects
to the remote kernel.

## Notebook sections

| Section | Content |
| --- | --- |
| 0 | Recompute the lab4 test metrics from the checkpoints and compare with `results/final_metrics.csv` |
| 1 | Weight spectra, effective rank, latent-space utilisation, per-dimension error decomposition, CAE filters |
| 2 | Grad-CAM for the ResNet-18 backbone, Integrated Gradients and SmoothGrad for the CAE, quality against the ground-truth masks |
| 3 | Patch- and pixel-level deletion/insertion, stability under input transforms, model-parameter randomisation sanity check |
| 4 | False positives / false negatives at the best and calibrated thresholds, defect size effects, synthetic photometric and texture shifts |
| 5 | Latency, FLOPs, XAI overhead and deployment recommendation |

Outputs are written to `results/lab5/` and `reports/figures/lab5/`. The lab4 results, decisions and
figures are kept in `results/` and `reports/figures/` as a reference.

## Layout

```
src/anomaly_lab/            lab4 pipeline (unchanged)
  xai.py                    attribution, perturbation, stability and shift tools
notebooks/lab5_xai.ipynb    executed notebook (main deliverable)
scripts/setup_assets.sh     link data and copy checkpoints from the lab4 working copy
scripts/start_jupyter.sh    JupyterLab on 127.0.0.1:8889 for the Jupyter MCP server
results/                    lab4 result files, plus results/lab5/ from the notebook
reports/figures/            lab4 figures, plus reports/figures/lab5/
docs/lab4-report.pdf        the lab4 report used as a reference
```

Raw data and checkpoints are not committed (`data/`, `checkpoints/` are in `.gitignore`).
