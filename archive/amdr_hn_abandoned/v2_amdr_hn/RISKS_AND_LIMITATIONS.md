# Risks, Structural Biases & Limitations — AMDR-HN v2

> **Transparency Standard:** Peer reviewers reject papers that conceal structural dataset biases or experimental constraints. Every known threat below is tied directly to a mitigation or explicit scope boundary.

---

## 1. Scientific & Data Threats

1. **Label Circularity Risk (`Weak Physics -> Human Mask1`) `[Critical]`**
   - **Risk:** Even Fusioka's manual reference `mask1` is annotated visually with the aid of NIR/SWIR false-color composites (`Fusioka 2024a`), sharing optical signal cues with `Kato`/`Liu`/`Murphy`. Thus `mask1` is an imperfect human consensus rather than ground-deployed thermal sensors.
   - **Mitigation:** Report **cross-dataset transfer onto `CalFire S2-25Fires`'s independent mask-blind `233`-chip analyst benchmark** (created via a distinct pipeline and protocol across `25` California incidents), plus zero-fire scene FPR and Seamline OOD checks.

2. **Extreme Tile Pixel Skew (`67.87%` Top-4 vs `T36LWL` Scattered Small Fires) `[Verified]`**
   - **Risk:** Micro-averaged IoU/F1 across all pixels is heavily dominated by 4 megafire tiles (`T49WFM` alone contributes `24.29%`), potentially hiding failure on `1–2 px` nascent fires like `T36LWL` (`107` patches, `765` px).
   - **Mitigation:** Mandate **Scene-Macro F1/IoU**, **Size-Stratified IoU (`1–2 px`, `3–10 px`, `>10 px`)**, and **Connected-Component F1** alongside global micro metrics.

3. **Limited Scene Count (`N = 22` fire tiles / `24` Fusioka clusters) for Statistical Power `[Structural]`**
   - **Risk:** With only `22` independent fire scenes in Fusioka (`~4–5` test tiles per fold), noisy single-scene outliers (`T39TWN`: `2,983` px in just `2` patches) create high fold variance, limiting parametric normality tests.
   - **Mitigation:** Pair `5`-fold cluster-disjoint CV with `1,000 km` macro-regional holdouts, **non-parametric paired Wilcoxon / `10,000`-bootstrap cluster CIs**, **McNemar's test**, and external **`CalFire S2-25Fires` (`25` additional independent fires, `233` chips)** raising independent events to `47`.

4. **Remaining Spatial Proximity & Shared-Swath Correlation `[Verified]`**
   - **Risk:** Fusioka tiles share `9` mid-range pairs (`757–1,612 km`) and `3` shared-swath dates (`20200823T072619`, `20200821T105631`, `20200827T141049`).
   - **Mitigation:** Lock `{T52VFQ, T52WES}` (`223.1 km`) and `{T39TWN, T39UXT}` (`509.8 km` + shared swath) together in primary CV AND verify biome generalization on held-out `1,000 km` macro-blocks (`Exp 4 Track A`).

5. **Kato Anchor Bias Against Cool/Smoldering Fires & Dual-Saturation Inversion `[Addressed in v2]`**
   - **Risk:** `Kato` achieves `97.03%` precision at `27.05%` recall (`missing 73%` of small/cool fires); conversely, un-exempted `B12 > B11` drops extreme saturated fire cores (`DN=65535` / `Caldor 5,290 px` bug).
   - **Mitigation:** `v2` pairs **saturation exemption `Φ_fire_sat`** with **PU masking (`U`, `w=0`) / `nnPU`** on cool ambiguous fringes, ensuring neither hot cores nor cool edges are pushed to `y = 0`.

6. **Cross-Product L1C vs L2A Gap (`Fusioka` vs `CalFire`) `[Architectural]`**
   - **Risk:** `Fusioka` provides raw `uint16` Top-of-Atmosphere L1C bands while `CalFire` provides linearly clipped `[0..0.60, 0..0.50, 0..0.45]` `uint8` Bottom-of-Atmosphere L2A composites (`3`-band only). Atmospheric aerosols and linear clipping attenuate peak SWIR magnitudes.
   - **Mitigation:** Strictly separate Track B1 (native CalFire weak-to-human) and Track B2 (stretch-matched Fusioka→CalFire zero-shot transfer); **never** mix raw tensors inside training batches.

---

## 2. Engineering & Compute Risks

1. **`Phase 0.5` NVIDIA Driver Blocker `[Current Blocker]`**
   - **Risk:** Host Linux currently binds `nouveau` (`nvidia-smi` unavailable; `torch.cuda.is_available() == False`), blocking GPU training.
   - **Mitigation:** Execute `Phase 0.5` first (install signed proprietary NVIDIA driver + re-align `.venv` / `pyproject.toml` / `tests/` before downloading `~16 GB` data).
2. **`14 Gi` RAM / `6 GB` VRAM / `120 GB` Disk Contention `[Operational]`**
   - **Risk:** Unzipping `14.76 GB` GeoTIFFs + `CalFire 894 MB` + checkpoints can exhaust `/dev/nvme0n1p4` (`120 GB` free) or swap `14 Gi` RAM if `num_workers > 4` caches full scenes.
   - **Mitigation:** Keep **patched `.npy` / `256×256` extracted patches** (~`18–25 GB` total unzipped, deleting raw `.zip` after checksum verification if needed), cap `num_workers <= 4`, `AMP fp16`, `batch_size = 8–16`, and prune old fold optimizer states (`outputs/ < 5 GB`).
3. **Sentinel-2 Optical Cloud/Dense Smoke Blindness `[Intrinsic Scope Limit]`**
   - Passive `20 m` optical/SWIR cannot penetrate opaque water clouds without SAR (`S1`) or temporal multi-date baselines (`TS-SatFire`). Explicitly acknowledged as future scope limitation, not a flaw hidden by benchmarks.
