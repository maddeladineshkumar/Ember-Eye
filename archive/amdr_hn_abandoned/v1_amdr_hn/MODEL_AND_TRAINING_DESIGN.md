# Model Architecture, Sampling, Training & Hardware Design (`MODEL_AND_TRAINING_DESIGN.md`)

---

## 1. Architecture Philosophy: Simplicity & Attribution Clarity

Rather than inventing an unmotivated attention or Mamba block that duplicates **Fusioka et al. (2026, *IEEE TGRS*)**, **DAFDM (2025, *IEEE J-STARS*)**, or **DualSight-Fire (2026, *IEEE TGRS*)**, our primary contribution operates at the **supervision, physical topology, and hard-negative training formulation (`AMDR-HN`)**. Therefore:
- Every weak-supervision comparison (`Voting`, `Intersection`, `Soft Mean`, `OHEM`, `AMDR-HN`) trains the **identical standard backbone**: **`ResNet18-UNet`** (`segmentation_models_pytorch` / standard U-Net decoder, ImageNet-initialized `3`-band input, `~14.3M` total parameters, output shape `[B, 1, 256, 256]` continuous fire logits).
- **Input Representation:**
  - **Primary 3-Band Interface (Cross-Compatible with `seamline_patches.zip`):** `(B12, B11, B8A)` (`2.190 µm`, `1.610 µm`, `0.865 µm`, native `20 m` L1C).
  - **Input Transform:** `R = max(dn.astype(float32) / 10000.0, 0.0)` (**no `[0, 1]` clipping**), `x_log = log1p(R)`, standardized strictly per-channel using `train_clusters` `float64` `valid_mask` mean/std (`std >= 1e-6`).
  - **Supporting 6-Band Red-Edge Ablation:** `(B5, B6, B7, B8A, B11, B12)` (`[0.705..2.190 µm]`) evaluated on the `26` full-stack scenes (`with ImageNet-averaged or Kaiming-init 6-ch conv1`).

---

## 2. Benchmark & Competitor Architectures Implemented

| Variant ID | Encoder / Decoder & Input | Key Purpose in Study |
|---|---|---|
| **`M0` Physical Rules (`0`-Param)** | `Kato–Nakamura`, `Murphy`, `Liu`, `Voting (>=2/3)`, `Intersection (3/3)` | Non-learned physical bounds reproducing/verifying Fusioka `2024` baselines + pre-scaling `sat == 65535` audit |
| **`M1` Weak-Supervision Baselines (Same `ResNet18-UNet`)** | `Voting U-Net`, `Intersection U-Net`, `Soft-Mean (V/3) U-Net`, `Label-Smoothing Voting`, `Voting + OHEM`, `AIO2/BAKD-style EMA Consistency` | Isolates causal gains of `AMDR` asymmetry + `HN` suppression without changing backbone capacity |
| **`M2` Literature DL Competitors (`Full-Manual` & `Hybrid` Regimes)** | `Fusioka U-Net-BN`, `SegFormer-B0`, `DAFDM (3-band, VGG16 + EFPM_ECA)`, `DAFDM + ThermalAnomalyBranchPP`, `DualSight-Fire (CBMB + SpatialFocalLoss)` | Honest peer-reviewed *J-STARS / TGRS* comparison under strictly fixed **cluster-disjoint CV** |
| **`M3` Proposed Method (`AMDR-HN`)** | `ResNet18-UNet` + **`AMDR` 5-stratum decomposition + EMA arbitration + Halo/Parallax/SWIR Hard-Negative Suppression** | Evaluated identically across `0`-Manual (`weak only`), `1–3`-Scene Hybrid, and `Full-Manual` |

---

## 3. Minibatch Sampling & Strict D4 Augmentation (`Train Only`)

### 3.1 Balanced Patch Sampling Inside `train_clusters`
Because overall fire pixel prevalence across `12,584` patches is `~0.024%` (`387` fire-bearing patches out of `11,983` non-zero patches), pure uniform epoch iteration visits mostly `V=0` empty backgrounds (`> 96%` batches lack anchors). During training **only**:
- **Structured Epoch Sampling Ratio (`256 × 256` patches from `train_clusters` with `valid_fraction >= 0.20`):**
  - **`50%`** Candidate-Anchor Patches (`patches containing C ∪ C_sec` / `V >= 1`, `or` `mask1 > 0` in supervised regimes).
  - **`25%`** Hard-Negative Empty Patches (`V = 0` or `S_viol` only, with top-quartile `R_B12` reflectance, bright clouds, urban structures, or `S_viol` artifacts within `train_clusters`).
  - **`25%`** Uniform Random Empty `Valid` Patches from `train_clusters`.
- **100% Unfiltered Inference:** Validation (`inner_val_clusters`), outer test folds (`4–5` unseen scenes), and `441` OOD seamline patches are **NEVER** filtered or resampled—every non-empty `valid_mask` pixel is predicted and scored.

### 3.2 Exact `D4` Discrete Geometry Augmentation
Use **only** the 8 exact discrete dihedral transformations (`D4`: `0°, 90°, 180°, 270°` rotations + horizontal/vertical flips). Arbitrarily angled affine rotations (`e.g. RandomRotation(0..360)`) are **explicitly avoided** because bilinear resampling blends `NO_DATA = 0`, hot core pixels, and binary/soft labels across `20 m` boundaries!

---

## 4. Training Schedule, Optimization & Inference Calibration

| Setting | Specification | Justification |
|---|---|---|
| **Precision & Device** | `PyTorch AMP FP16` on `CUDA` (`loss` reduction strictly in `FP32`) | Fits effortlessly in `6 GB` VRAM with fast tensor cores |
| **Optimizer & LR** | `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), Cosine Annealing (`eta_min = 1e-6`), `40` epochs | Standard smooth convergence without `inner_val` overfitting |
| **Batch Size (`BS`)** | `16` (`256×256×3`, `FP16`) (`BS = 8` for dual-decoder `DualSight-Fire` if needed) | `~1.4–2.2 GB` VRAM peak (`> 3.5 GB` margin on `RTX 4060 6 GB`) |
| **EMA Teacher (`S_cand` Arbitration)** | Exponential Moving Average decay `m = 0.99`, warmup `E_warm = 8` epochs, `τ_hi = 0.75, τ_lo = 0.25` | Stabilizes isolated-candidate arbitration after core learning (`also ablated w/o EMA`) |
| **Model Selection & Thresholding** | Tune `checkpoint`, scalar Temperature `T*`, and threshold `τ*` (`grid [0.05..0.95]`) strictly on cluster-disjoint **`inner_val_clusters`** | Zero test-scene contamination (`outer test fold untouched`) |
| **Multi-Seed Reproducibility** | `3` deterministic seeds (`42, 1337, 2026`) per key variant; report `mean ± std` | Quantifies optimization variance on `n = 22` scenes |

---

## 5. Exact Local Hardware Feasibility Audit (`RTX 4060 Laptop 6 GB / 16 GB RAM / 1 TB SSD`)

Verified directly against host inspection (`NVIDIA AD107M GeForce RTX 4060 Max-Q / Mobile`, `14 GiB` usable Linux RAM, `120 GB` free NVMe partition out of `1 TB` physical SSD; `Python 3.11.18`, `torch 2.15.0+cu132`):

1. **Driver Prerequisite (Critical Pre-Phase 1/2 Action):** Current Linux host booted with `nouveau` (`torch.cuda.is_available() == False`). Switch Linux to proprietary NVIDIA driver (`nvidia-driver-550+` matching CUDA) **or** verify Windows native CUDA environment on the same dual-boot laptop before starting Phase 2 GPU training.
2. **VRAM Profile (`6 GB` Cap):**
   - `ResNet18-UNet` (`14.3M`) at `BS=16`, `256×256`, `FP16`: **`~1.5 GB` peak VRAM** (even with EMA teacher `eval/no_grad` buffer: `< 1.8 GB`).
   - `SegFormer-B0` (`3.7M`): **`< 1.3 GB` VRAM**.
   - `DAFDM / DAFDM+ThermalAnomalyBranchPP` (`VGG16` `~15–20M`): **`~2.2–2.6 GB` VRAM**.
   - `DualSight-Fire` (dual decoder): use **`BS = 8`** + `AMP FP16` if peak exceeds `~3.8 GB` (`well inside 6 GB`).
3. **Host RAM (`16 GB` Cap):**
   - Never cache all `12,584` TIF stacks unpacked in memory (`~14 GB`). Pre-index patch paths + scalar metadata in SQLite/Parquet (`< 20 MB`), stream `256×256` `uint16` patches on demand (`~400 KB/patch`), keeping DataLoader RAM **`< 2.5 GB`**.
4. **Storage Budget (`120 GB` Free Partition / `1 TB` SSD):**
   - Download peak (`14 GB` main zip + `403 MB` seamlines zip + unpacked TIFs): **`~28.4 GB`**, dropping immediately to **`~14 GB` steady-state** (or **`< 4 GB`** if retaining only the cropped `256×256` L1C patches + seamlines once full-scene `5,490×5,490` detector parity is verified!).
   - Active checkpoints + compressed `.npz` prediction maps across 5 folds: **`< 200 MB`**.
5. **Estimated Student Timeline / Compute:** With balanced epoch sizing (`~250` steps/epoch × `40` epochs), each fold trains in **`~2–4 minutes` on RTX 4060 `FP16`** (`~12–20 min` per 5-fold CV; full multi-seed matrix `~4–6 GPU-hours`), completing comfortably in `3–4` weeks alongside engineering and write-up.
