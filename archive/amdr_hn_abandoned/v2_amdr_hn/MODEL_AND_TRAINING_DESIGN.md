# Model & Training Design — AMDR-HN v2

> **Design Principle:** `AMDR-HN v2` isolates the scientific impact of **supervision quality** from backbone scaling while proving cross-architecture generality within a strict **local `6 GB` VRAM / `14 Gi` Linux RAM** envelope.

---

## 1. Selected Backbones & Exact Roles (`6 GB VRAM Budget`)

All training runs execute on local `RTX 4060 Laptop (6 GB VRAM)` with `PyTorch 2.x + CUDA AMP (fp16)`, `256×256` spatial patches, `batch_size = 8–16` (`grad_accum = 2–4` -> **effective `32`**), and `num_workers <= 4` (`persistent_workers=False` to stay safely inside `14 Gi` RAM).

| Model | Encoder / Decoder Design | Approx. Params (`3`-ch) | Peak AMP VRAM (`bs=16, 256²`) | Role in `AMDR-HN v2` |
|---|---|---|---|---|
| **`ResNet18-UNet`** (`smp`) | ImageNet ResNet18 + symmetric U-Net skip decoder | `~14.3 M` | `~1.1–1.4 GB` | **Primary Supervision Testbed** (runs all `10` baselines, `9` ablations, and label-efficiency curves) |
| **`ResNet34-UNet`** (`smp`) | Deeper ResNet34 U-Net (matches `CalFire 2026` reference model) | `~24.4 M` | `~1.6–1.9 GB` | **CalFire `S2-25Fires` Direct Comparator & Depth Check** |
| **`UNetFormer`** (`Wang et al., ISPRS 2022`) | **ResNet18 CNN encoder + Global-Local Transformer Block (GLTB) decoder** | **`~11.7 M`** | `~1.4–1.8 GB` (`bs=8–16`) | **Modern Hybrid CNN–Transformer Backbone** proving `AMDR-HN v2` generalizes beyond pure U-Nets without heavy ViT `16×16` patching |
| **`DAFDM`** (`Gao 2025` / `Fusioka 2026` `hybrid`) | Edge-Feature Pyramid Active-Fire CNN (`+ optional spectral index branch`) | Verify exact on inst. | `~1.5–2.2 GB` (`bs=8–16`) | **Domain-Specific Active-Fire SOTA Comparison** (`Voting` vs `AMDR-HN v2`) |
| **`SegFormer-B0`** (`Xie et al., 2021`) | Lightweight hierarchical MiT-B0 transformer (`4×` overlapping stem) | `~3.7 M` | `~1.1–1.5 GB` | **Pure-Transformer Contrast Test** (checks `4×` patch-stem loss on `1–2 px` tiny fires per `Kovaleski 2026`) |
| **`DualSight-Fire` *(Optional Challenger)*** | Dual-decoder seg + background recon (`He et al., TGRS 2026`) | Inspect upstream repo in Phase 2 | Must verify `<= 4.5 GB` at `bs=8` | Run **only** if `github.com/HIAS-Zhao/fire-segmentation` adapts cleanly to S2 in `<= 2 days`; never block core matrix |

**Explicitly Excluded Models & Why:**
- **`UNet++` / Dense Nested Skips:** Excess activation VRAM footprint during gradient accumulation on `6 GB`.
- **`DeepLabV3+` / `SegNeXt`:** Published evidence proves `DeepLabV3+` under-recalls small active fires (`Kovaleski 2026`), and `SegNeXt` completely collapsed to `0` fire pixels on `99.96%` imbalanced scenes (`Gao 2025`, Table III).
- **Heavy ViT Foundation Models (`Prithvi`, `SatMAE`, `Clay`, `SAM2`):** `>100M` params + `16×16` patch tokens destroy native `20 m` single-pixel fire fidelity unless complex high-res skip adapters are engineered out-of-budget.

---

## 2. Input Channels & Band Initialization (`Strict Anti-Confound Rule`)
1. **Primary Benchmark (`3`-band):** `(B12, B11, B8A)` mapped to `(R, G, B)` channels (`SWIR2, SWIR1, NIR`) for ImageNet encoder weight reuse (`Fusioka 2024a`, `CalFire 2026`). Ensures 1:1 architectural comparability across `ResNet18-UNet`, `ResNet34-UNet`, `UNetFormer`, `DAFDM`, `SegFormer-B0`, and seamless zero-shot transfer to `CalFire S2-25Fires`.
2. **Controlled Spectral Ablation (`6`-band):** `[B5, B6, B7, B8A, B11, B12]` (adds `20 m` red-edge bands via first-layer weight inflation: channels `4–6` warm-started from SWIR/NIR pretrained filters; channels `1–3` mean/scaled init). Evaluated **strictly separately** on Fusioka full scenes so band additions never confound supervision gains. *(During Phase 1 EDA, verify whether Fusioka full-scene GeoTIFFs bundle 6 or 10 bands; if 10 bands exist, log `B2/B4` availability without inflating the `6`-band spec.)*
3. **Input Scaling & Numerics:**
   - Pre-scaling (`uint16` raw DN): extract `valid_mask = ∧(dn != 0)` and `sat_swir = (dn_B11 == 65535) | (dn_B12 == 65535)`.
   - Convert to `float32(dn) / 10000.0` (unclipped!) and transform with **domain-fixed `log1p` + channel standardization** or fixed Fusioka/CalFire scaling (`ablate raw vs log1p(R)` in Phase 2 sanity checks because `R_B12` reaches `~6.55`!). **Never normalize per-patch** (destroys absolute radiance thresholds separating burning fires from cold scenes).

---

## 3. Sampling, Augmentation & Optimization Schedule
- **Discrete `D4` Dihedral Augmentations Only:** Random `{0°, 90°, 180°, 270°}` rotations + random horizontal/vertical flips (`8` exact symmetries). Zero bilinear/bicubic rotation, scaling, MixUp, or CutMix (which smear single-pixel SWIR signatures) and zero brightness/contrast jitter.
- **Imbalance-Aware Patch Sampling:** Standard epoch sweeps sample all empty valid patches uniformly OR apply bounded foreground oversampling (`~1:3` fire-containing : valid background/hard-clutter patches) — **every baseline (`Voting`, `SCE`, `nnPU`, `AMDR-HN v2`) receives identical batch sampling & augmentation** so sampler effects never masquerade as loss gains. *(Also test unweighted full-patch evaluation metrics across every pixel.)*
- **Optimizer & Schedule:** `AdamW` (`lr = 3e-4` for UNets/UNetFormer; `6e-5` backbone / `3e-4` decoder for `SegFormer-B0`), cosine annealing over `40–60` epochs, weight decay `1e-4`, `GradScaler(enabled=True)`, early stopping & inner-val threshold $\tau^*$ / temperature $T$ strictly on inner validation folds (selecting best `Inner-Val Macro Fire F1`).
- **Pretrain Initialization Baseline Sensitivity:** Run ImageNet pretrained encoders primarily; run a targeted `random-init` vs `ImageNet-init` check on `ResNet18-UNet` (`3`-band) in Exp 3 to quantify inductive bias on small `22`-scene counts.
