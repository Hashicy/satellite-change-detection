# PCTF-CD: Robust Satellite Image Change Detection under Appearance & Domain Shifts

> **Proposed Research Title**: *Beyond Pixel Differencing: Lightweight Siamese CNN-Transformer Networks for Robust Remote Sensing Change Detection under Seasonal, Illumination, and Domain Shifts*  
> **Literature Review & Reading Tracker**: [docs/literature_review.md](docs/literature_review.md)

---

## 1. Central Research Question & Hypotheses

**Central Research Question**:  
> *How can lightweight temporal feature representations maintain reliable satellite change detection under realistic appearance perturbations and limited computational resources?*

### Hypotheses
- **H1 — Multi-Scale Representation**: Combining multi-scale local CNN difference features ($D_i = |F_i^{T_1} - F_i^{T_2}|$) with lightweight global attention at lower-resolution stages improves detection across both small and large structural changes compared to pure local CNN differencing.
- **H2 — Perturbation-Consistent Robustness**: Training with asymmetric seasonal/illumination perturbations and a weak-anchor consistency objective ($\mathcal{L}_{\text{cons}}$) reduces false-positive predictions under appearance shifts *beyond* strong data augmentation alone.
- **H3 — Hardware Efficiency**: A ResNet-18-based Siamese hybrid model with compact attention achieves competitive clean and corrupted performance while fitting comfortably within an $\le 8\text{ GB}$ memory budget.

*(These are falsifiable research hypotheses to be evaluated experimentally; no performance gains are assumed prior to benchmarking.)*

---

## 2. Method Overview: PCTF-CD

**PCTF-CD** (*Perturbation-Consistent Temporal Feature Learning for Change Detection*) consists of three components:
1. **Shared Multi-Scale Siamese Encoder**: ImageNet-pretrained `ResNet-18` extracts features $\{F_1^t, F_2^t, F_3^t, F_4^t\}$ for $t \in \{T_1, T_2\}$ and computes multi-scale temporal differences $D_i = |F_i^{T_1} - F_i^{T_2}|$.
2. **Lightweight Temporal Attention**: Compact spatial/token attention applied at lower-resolution difference stages to suppress isolated radiometric noise while preserving spatial context.
3. **Asymmetric Perturbation-Consistency Training**:
   - Each training pair $(T_1, T_2)$ produces a **weakly augmented** view and a **strongly photometrically augmented** view (with *independent* color/brightness/gamma/shadow shifts applied to $T_1$ and $T_2$, while any geometric transforms are shared across $T_1, T_2,$ and mask).
   - Both views share the same ground-truth change mask $Y$. The total objective is:
     $$\mathcal{L} = \mathcal{L}_{\text{BCE}}(P^{\text{weak}}, Y) + \lambda_1 \mathcal{L}_{\text{Dice}}(P^{\text{weak}}, Y) + \lambda_2 \mathcal{L}_{\text{cons}}(\text{sg}(P^{\text{weak}}), P^{\text{strong}})$$
   - Stopping gradients ($\text{sg}$) on the weak anchor prevents trivial collapse toward degraded predictions. A strict **`PCTF-CD (aug-only, \lambda_2 = 0)`** control isolates the effect of $\mathcal{L}_{\text{cons}}$.

---

## 3. Hardware & Execution Split

| Environment | Hardware | Responsibilities |
| :--- | :--- | :--- |
| **Local Development** | Apple M3 (8 GB unified memory) | Literature review, LEVIR-CD patching, dataloader & model unit tests, 1–2 epoch smoke tests (`batch_size=2..4`), qualitative visualization, and `GeoChange AI` inference app |
| **Compute Cluster** | College NVIDIA GPUs | Full 50–100 epoch training runs, multi-seed runs, cross-dataset evaluation, and **all** efficiency benchmarks (FPS, latency, peak VRAM) |

**Engineering rule**: All scripts use YAML configs (`configs/`), device-agnostic selection (`cuda` → `mps` → `cpu`), and CUDA-only AMP (`torch.amp`) so code validated locally runs identically on college GPUs. Efficiency metrics (latency, FPS, peak VRAM) will only be compared on the same NVIDIA GPU.

---

## 4. Experimental Protocol

### 4.1 Datasets & Leak-Free Splits
1. **LEVIR-CD (Primary Benchmark)**:
   - 637 VHR ($1024 \times 1024$, $0.5\text{ m/px}$) pairs using the official image-level split: **445 train / 64 val / 128 test**.
   - Cropped into non-overlapping **$256 \times 256$** patches (16 per image $\to$ 7,120 train / 1,024 val / 2,048 test) strictly *after* splitting to prevent scene overlap leakage.
2. **WHU-CD (Zero-Shot Cross-Domain Building Benchmark)**:
   - Building-change aerial imagery ($0.3\text{ m/px}$, Christchurch, NZ). Shares the building-change label definition with LEVIR-CD, enabling clean cross-domain evaluation without label-taxonomy mismatch.
3. **SYSU-CD (Broad Land-Cover Benchmark)**:
   - 20,000 $256 \times 256$ pairs ($0.5\text{ m/px}$, Hong Kong) covering buildings, roads, vegetation, and groundwork. Evaluated separately (and/or with explicit label-taxonomy caveats when testing LEVIR-CD models).
4. **OSCD (Optional Extension)**:
   - Sentinel-2 multispectral imagery for geographical/sensor transfer exploration.

### 4.2 Baselines & Controls
| Model | Role | Priority |
| :--- | :--- | :--- |
| **FC-Siam-Diff** | Lightweight CNN Siamese baseline | Essential |
| **SNUNet-CD** | Dense multi-scale CNN + ECAM baseline | Essential |
| **BIT** | ResNet-18 + compact token transformer baseline | Essential |
| **ResNet-18 Siamese U-Net** | Pretrained-backbone bridge (no attention, no $\mathcal{L}_{\text{cons}}$) | Essential |
| **PCTF-CD ($\lambda_2=0$)** | Strong photometric augmentation control (no consistency loss) | Essential |
| **PCTF-CD (Full)** | Proposed multi-scale + lightweight attention + $\mathcal{L}_{\text{cons}}$ | Essential |
| **ChangeFormer** | Hierarchical transformer comparator (college GPU only) | Stretch |

### 4.3 Evaluation Suite & Metrics
- **Standard & Robustness Benchmarks**:
  1. Clean LEVIR-CD test set.
  2. Controlled corruption suite on LEVIR-CD test set (reported per corruption type and severity): brightness/contrast/gamma shifts, color-temperature/seasonal hue shifts, synthetic shadows, and small geometric misregistrations (with aligned ground-truth masks).
  3. Cross-domain evaluation (LEVIR-CD $\to$ WHU-CD; independent SYSU-CD evaluation).
  4. Ablations: w/o attention, w/o $\mathcal{L}_{\text{cons}}$ (aug-only), w/o multi-scale fusion, feature-level vs. probability-level consistency, and clean-only augmentation.
- **Metrics**:
  - **Change-class F1**, **Change-class IoU**, **Precision**, **Recall**, **PR-AUC**, and **Boundary F1**.
  - **Unchanged-pixel False Positive Rate (FPR)** under seasonal/illumination corruptions (direct test of H2).
  - **Efficiency** (measured on single NVIDIA GPU): Parameters (M), FLOPs (G), Peak VRAM (MB), Latency (ms/pair), Throughput (FPS).

---

## 5. Repository Structure

```text
satellite-change-detection/
├── app/                # GeoChange AI demo (Streamlit / FastAPI + GeoTIFF/GeoJSON export)
├── checkpoints/        # Saved model weights (gitignored)
├── configs/            # YAML experiment & model configs
├── data/               # raw / processed / splits (gitignored)
├── docs/               # Literature review and research notes
├── experiments/        # Training logs, metrics, plots (gitignored)
├── notebooks/          # Exploratory visualization & error analysis
├── src/
│   ├── datasets/       # LEVIR-CD / WHU-CD / SYSU-CD loaders & corruption transforms
│   ├── evaluation/     # Metrics (F1, IoU, PR-AUC, Boundary F1, FPR) & profiling
│   ├── losses/         # BCE + Dice + stop-grad consistency loss
│   ├── models/         # FC-Siam-Diff, SNUNet-CD, BIT, ResNet18-UNet, PCTF-CD
│   └── training/       # Device-agnostic trainer, checkpointing, seeding
├── tests/              # Unit tests for shapes, losses, splits, and corruptions
├── requirements.txt
└── README.md
```

---

## 6. Environment Setup

Using the existing virtual environment (`pctf_env`, Python 3.11):

```bash
source pctf_env/bin/activate
pip install -r requirements.txt
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'mps:', torch.backends.mps.is_available())"
```

---

## 7. Current Roadmap

- [x] Project skeleton & environment (`pctf_env`) initialized
- [x] Literature review template & reading matrix ([docs/literature_review.md](docs/literature_review.md))
- [ ] **Milestone 1**: LEVIR-CD `256x256` patching pipeline + leak-free split verification + `FC-Siam-Diff` baseline & unit tests
- [ ] **Milestone 2**: `ResNet-18 Siamese U-Net`, `SNUNet-CD`, and `BIT` baselines
- [ ] **Milestone 3**: `PCTF-CD` implementation + controlled corruption benchmark + ablations
- [ ] **Milestone 4**: Cross-domain evaluation (`WHU-CD` / `SYSU-CD`) + `GeoChange AI` application (`ONNX` / `Rasterio` / `Streamlit`)
