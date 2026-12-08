# Literature Review & Reading Guide: Robust Satellite Image Change Detection

> **Project**: PCTF-CD — Perturbation-Consistent Temporal Feature Learning for Change Detection  
> **Central Research Question**: *How can lightweight temporal feature representations maintain reliable satellite change detection under realistic appearance perturbations and limited computational resources?*

---

## 1. Problem Synthesis: Why Naive Differencing Fails

Bitemporal remote sensing change detection (CD) aims to produce a pixel-level binary mask indicating meaningful structural or land-cover changes between two co-registered images acquired at $T_1$ and $T_2$.

In practice, radiometric and geometric differences between $T_1$ and $T_2$ frequently overwhelm true semantic signals:
- **Illumination & shadow shifts**: different solar zenith/azimuth angles cast varying building and tree shadows.
- **Seasonal / phenological shifts**: vegetation color, leaf cover, soil moisture, and water turbidity change without structural ground change.
- **Sensor & atmospheric variations**: contrast, white balance, haze, and calibration differences across acquisition dates or platforms.
- **Residual geometric misregistration**: sub-pixel or small-pixel offsets shift sharp building edges, causing false alarms along roof boundaries.

Early pixel-algebraic differencing and naive stacked-input CNNs struggle to separate these **pseudo-changes** from **true structural changes** (new construction, demolition, urban expansion) without either heavy parameter counts or brittle overfitting to training-domain lighting.

---

## 2. Evolution of Deep Change Detection Architectures

The literature relevant to this project spans five complementary threads:

### 2.1 Classical Siamese CNN Baselines (Feature Differencing)
- **FC-EF / FC-Siam-Conc / FC-Siam-Diff** (*Daudt et al., IEEE ICIP 2018* — "Fully Convolutional Siamese Networks for Change Detection"):
  - Introduced end-to-end U-Net-style FCNs for bitemporal CD.
  - Demonstrated that weight-sharing Siamese encoders + multi-scale absolute skip-feature differencing (`FC-Siam-Diff`) provide a strong inductive bias for comparing $T_1$ and $T_2$ representations while remaining lightweight.
  - **Limitation**: Purely local convolutional receptive fields struggle with global scene context and large-scale radiometric/shadow discrepancies.

### 2.2 Multi-Scale Spatial-Temporal Attention
- **STANet** (*Chen & Shi, Remote Sensing 2020* — "A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection"):
  - Introduced the **LEVIR-CD** benchmark (637 VHR $1024 \times 1024$ pairs at $0.5\text{ m/px}$, 445 train / 64 val / 128 test).
  - Explicitly motivated self-attention for handling illumination variations and misregistration by computing spatial-temporal attention across partitioned multi-scale subregions.
  - **Limitation**: Dense pixel-pair self-attention incurs quadratic memory/compute overhead with spatial resolution unless carefully partitioned.

### 2.3 Dense Multi-Scale Feature Preservation
- **SNUNet-CD** (*Fang et al., IEEE GRSL 2022* — "SNUNet-CD: A Densely Connected Siamese Network for Change Detection of VHR Images"; repo: `likyoo/Siam-NestedUNet`):
  - Combines a Siamese encoder with NestedUNet (UNet++) dense skip connections to retain high-resolution localization details lost under repeated pooling/striding.
  - Uses an **Ensemble Channel Attention Module (ECAM)** for deep supervision and cross-scale feature weighting to suppress irrelevant appearance noise and sharpen object boundaries.
  - **Limitation**: Dense nested skip pathways increase activation memory footprint during training, making batch size / VRAM management important on $\le 8\text{ GB}$ hardware.

### 2.4 Compact Token & Hierarchical Transformers
- **BIT** (*Chen, Qi & Shi, IEEE TGRS 2021* — "Remote Sensing Image Change Detection With Transformers"; repo: `justchenhao/BIT_CD`):
  - Replaces dense pixel-wise self-attention with a **Bitemporal Image Transformer** over compact semantic tokens ("visual words") extracted from a ResNet-18 backbone, then projects context-refined tokens back to pixel space.
  - Directly demonstrates that combining a pretrained lightweight CNN with compact transformer attention captures long-range spatial-temporal context at low parameter and VRAM cost.
  - **Relevance to PCTF-CD**: Closest architectural sibling; serves as both an essential baseline and design inspiration for placing lightweight attention at lower-resolution feature stages.

- **ChangeFormer** (*Bandara & Patel, IEEE IGARSS 2022* — "A Transformer-Based Siamese Network for Change Detection"; repo: `wgcban/ChangeFormer`):
  - Replaces CNN encoders with a hierarchical transformer backbone paired with an MLP difference decoder.
  - Useful reference point for multi-scale transformer encoding vs. lightweight hybrid CNN-Transformer trade-offs, though heavier to train from scratch under tight memory constraints.

### 2.5 Robustness, Cross-Domain Evaluation & Consistency Regularization
- **Benchmarking beyond single-domain building F1**:
  - **WHU-CD** (*Ji, Wei & Lu, IEEE TGRS 2018/2019*): Building change detection over Christchurch, NZ ($0.3\text{ m/px}$ aerial imagery, 2012 vs. 2016) — shares the **building-change label definition** with LEVIR-CD, making it a clean zero-shot cross-domain testbed.
  - **SYSU-CD** (*Shi, Liu et al., IEEE TGRS 2021*): 20,000 $256 \times 256$ pairs ($0.5\text{ m/px}$, Hong Kong) covering buildings, roads, groundwork, vegetation, and marine reclamation. *Crucial distinction*: because SYSU-CD labels broader land-cover changes than LEVIR-CD, zero-shot LEVIR-CD $\to$ SYSU-CD transfer reflects both **domain shift** and **label-taxonomy mismatch**.
  - **CrossCD-Eval** (cross-domain CD evaluation & normalization literature): Highlights how domain-specific radiometric/style shifts degrade standard CD models and motivates domain-aware normalization and systematic corruption/transfer testing.
- **Consistency Regularization** (*SemiCD* & semi-supervised consistency methods):
  - Enforces prediction or intermediate-feature invariance between weakly and strongly perturbed views of the same bitemporal pair.
  - Applied to supervised robustness (PCTF-CD): asymmetric photometric perturbations between $T_1$ and $T_2$ paired with a `stop_gradient` weak-anchor consistency objective ($\mathcal{L}_{\text{cons}}$) directly target **false-positive suppression** under appearance shifts rather than relying purely on heuristic data augmentation.

---

## 3. Comparative Architecture Matrix

| Model | Venue / Year | Backbone / Pretraining | Temporal Fusion Mechanism | Multi-Scale Handling | Primary Strength | Key Trade-off / Gap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FC-Siam-Diff** | ICIP 2018 | Custom Conv (scratch) | Absolute skip-feature difference | U-Net skip connections | Minimal parameters, fast baseline | Weak global context & illumination invariance |
| **STANet** | Remote Sensing 2020 | ResNet-18 (pretrained) | Spatial-temporal self-attention (PAM/BAM) | Multi-scale subregion partitioning | Handles misregistration & lighting cues | Higher memory cost for dense attention |
| **SNUNet-CD** | IEEE GRSL 2022 | NestedUNet (scratch) | Dense skip concatenation + ECAM | UNet++ nested pathways | Sharp boundaries, strong small-object recall | High activation memory due to dense skips |
| **BIT** | IEEE TGRS 2021 | ResNet-18 (pretrained) | Semantic tokenizer + Transformer encoder-decoder + diff | Single high-level feature map (standard variant) | Very strong accuracy-to-compute ratio | Limited multi-scale fusion; no explicit appearance-consistency loss |
| **ChangeFormer** | IGARSS 2022 | Hierarchical Transformer (MiT) | Multi-scale feature difference + MLP decoder | 4-stage hierarchical encoder | Strong global-local representation | Heavier compute/VRAM footprint |
| **PCTF-CD (Proposed)** | *This work* | ResNet-18 (pretrained) | Multi-scale $\|F_i^{T_1} - F_i^{T_2}\|$ + lightweight attention + perturbation consistency | 4-stage CNN + bottleneck attention | Targets false-positive suppression under appearance shifts at $\le 8\text{ GB}$ budget | Hypotheses H1–H3 to be tested experimentally |

---

## 4. Research Gap & Motivation for PCTF-CD

1. **Architectural novelty alone is saturated**: Hybrid Siamese CNN-Transformer + U-Net designs already exist; simply stacking attention onto ResNet-18 is not a defensible contribution.
2. **Clean test-set F1 hides appearance brittleness**: Models ranked closely on clean LEVIR-CD can diverge sharply under realistic seasonal color shifts, asymmetric brightness/gamma changes, synthetic shadows, or small misalignments.
3. **Consistency regularization is under-tested as a supervised robustness mechanism**: Most CD consistency papers focus on semi-supervised learning with unlabeled pairs. Systematically testing whether **asymmetric perturbation consistency** ($\mathcal{L}_{\text{cons}}$ with `stop_gradient` on the weak branch) improves corruption F1 and reduces unchanged-pixel FPR **beyond strong augmentation alone** yields a sharp, falsifiable research claim.

---

## 5. Structured Reading Checklist & Notes Log

Track reading progress here during Month 1. Fill in the **Notes** and **Code/Repro Observations** columns directly as you read each paper.

### Pass 1 — Core Reading (Weeks 1–2)
- [ ] **1. FC-Siam-Diff** (*Daudt et al., ICIP 2018*)
  - *Read for*: Encoder-decoder dimensions, skip-connection difference formulation (`|F1 - F2|`), class-imbalance loss choices.
  - *Notes*: `TBD`
- [ ] **2. STANet** (*Chen & Shi, Remote Sensing 2020*)
  - *Read for*: LEVIR-CD dataset construction & official splits, PAM/BAM spatial-temporal attention formulations, how illumination/misregistration motivate attention.
  - *Notes*: `TBD`
- [ ] **3. BIT** (*Chen et al., IEEE TGRS 2021*) — [Code](https://github.com/justchenhao/BIT_CD)
  - *Read for*: How ResNet-18 stage outputs are tokenized into $L$ semantic tokens, transformer encoder/decoder blocks, training hyperparameters on LEVIR-CD.
  - *Notes*: `TBD`

### Pass 2 — Baselines & Robustness Design (Weeks 2–3)
- [ ] **4. SNUNet-CD** (*Fang et al., IEEE GRSL 2022*) — [Code](https://github.com/likyoo/Siam-NestedUNet)
  - *Read for*: NestedUNet skip topology, ECAM channel attention, memory usage at `256x256`.
  - *Notes*: `TBD`
- [ ] **5. ChangeFormer** (*Bandara & Patel, IGARSS 2022*) — [Code](https://github.com/wgcban/ChangeFormer)
  - *Read for*: Hierarchical transformer stages, MLP difference decoder, parameter/VRAM scaling on $\le 8\text{ GB}$ GPUs.
  - *Notes*: `TBD`
- [ ] **6. Consistency & Cross-Domain CD** (*SemiCD / CrossCD-Eval / FixMatch-style consistency*)
  - *Read for*: Weak-to-strong augmentation design, `stop_gradient` / confidence thresholding, loss weighting $\lambda_2$ schedules, domain-shift evaluation protocols.
  - *Notes*: `TBD`
