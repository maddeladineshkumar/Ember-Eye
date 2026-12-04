# Scientific, Statistical & Technical Risks and Limitations (`RISKS_AND_LIMITATIONS.md`)

An honest research design discloses every structural limitation upfront and specifies concrete mitigations rather than concealing weaknesses behind complex terminology.

---

## 1. Dataset & Statistical Power Risks

1. **Limited Scene Count (`n = 22` Fire Tiles) & Extreme `67.87%` Fire-Pixel Skew:**  
   With `22` fire tiles (`20` fire clusters) where `4` megafires account for `67.87%` of all annotated fire pixels (`13,081 / 19,274`), pooled micro-IoU/F1 can be dominated by single scenes.  
   - **Mitigation:** Report **Macro Scene-Mean Fire F1** (`equal weight across all 22 fire scenes`), **`ScaleActiveFire` size-stratified IoU**, **10,000× cluster-bootstrap CIs**, and **Paired Wilcoxon (`n=22`)**, explicitly disclosing finite-sample statistical power as a dataset limitation in the paper.
2. **Absence of Direct Empirical Ground-Truth Inspection Prior to Phase 1 Download:**  
   Because dataset download is deferred to Phase 1, the exact per-scene coverage of `Kato = 1` across the `18` smaller/medium fire tiles and exact tile identity of all `441` patches inside `seamline_patches.zip` are not yet empirically measured.  
   - **Mitigation:** Enforced a mandatory **Phase 1 EDA Gate** before Phase 2 training: inspect `seamline_patches.zip` tile metadata, check `sat == 65535` parity, and verify `C` / `C_sec` anchor recall strictly on `train_clusters` so no fire scene collapses during weak training.
3. **No Thermal Infrared (`TIR / LST`) on Sentinel-2:**  
   Sentinel-2 stops at `2.19 µm` (`B12`), lacking Landsat-8 `TIRS` (`10.8 µm`). Very cool smoldering/sub-canopy fires without open flame brightness may remain indistinguishable from warm soil/sun-glint, representing a physical observability ceiling (`~85–90%` max F1 even with clean labels) that **Temperature Scaling + `AURC` risk-coverage curves** honestly flag via low confidence rather than hiding.
4. **Possible Single-Tile Provenance of `seamline_patches.zip`:**  
   Fusioka's `seamline_patches.zip` (`441` patches) may derive from a single or small set of cloudy scenes (`seam_generate_folds.py` mixes them with annotated scenes). Therefore, we keep `seamline_patches.zip` **100% out of training/validation** as an OOD stress benchmark while sourcing in-training hard negatives solely from `train_clusters`.

---

## 2. Methodological & Empirical Falsification Risks

1. **Risk That `0`-Manual `AMDR-HN` Fails to Beat `Voting U-Net + OHEM` Across Both Micro & Macro Metrics:**  
   If naive `Voting U-Net + OHEM` performs identically on clean test clusters, **`AMDR-HN` would be falsified**.  
   - **Why That Is Healthy Science:** Our experimental design directly pairs `Voting`, `Intersection`, `Voting + OHEM`, `AIO2/BAKD EMA`, and component ablations (`AMDR-only`, `HN-only`, `w/o EMA`) on the exact same `ResNet18-UNet` under identical `3`-seed cluster splits so any failure or partial win is reported transparently.
2. **SMA/EMA Drift on Isolated Singletons (`S_cand`):**  
   In severe class imbalance (`~0.024%`), unsupervised self-training on `S_cand` can confirm false positives if EMA threshold `τ_hi` is too low or warmup `E_warm` too short.  
   - **Mitigation:** Mask `S_cand` (`w = 0`) during the first `8` warmup epochs, require strict Planck monotonicity $\Phi_{\text{fire}}$ (`B12 > B11 > B8A`) before allowing EMA promotion, use conservative confidence margins (`0.75 / 0.25`), and always compare directly against `AMDR w/o EMA` (`w(S_cand)=0` throughout).
3. **`mask1` Human Annotation Edge Uncertainty:**  
   Human polygons along dense smoke plumes inevitably carry `~1` px ambiguity at `20 m`. Reporting near-fire `Ring FPR` (`2–6 px`) and `AURC` alongside pixel F1 prevents overfitting to noisy boundary pixels.

---

## 3. Infrastructure & Engineering Risks (`RTX 4060 Laptop`)

1. **Host CUDA Driver State (`nouveau` vs. NVIDIA Driver):**  
   `torch.cuda.is_available()` currently returns `False` on the Linux boot (`nouveau` active). Training U-Nets / SegFormer on CPU is prohibitively slow. Enabling the proprietary NVIDIA driver on Linux (or executing GPU phases on Windows CUDA on the same RTX 4060 laptop) is a mandatory Phase 0.5 gate.
2. **NTFS / Dual-Boot Storage Fragmentation (`120 GB` Free):**  
   During Phase 1 download (`14 GB + 403 MB`) + extraction (`~14 GB`), transient disk usage hits `~28.4 GB` before `.zip` deletion (`~14 GB` steady-state, or `< 4 GB` cropped patches). Always check `free_disk_gb >= 35 GB` before download and purge archives immediately after integrity checks.
3. **Active `tests/test_environment.py` Legacy Locks:**  
   Currently [tests/test_environment.py](../tests/test_environment.py) fails if `rasterio` is installed (`assert ModuleNotFoundError`) and asserts legacy `SEN2FIRE` config invariants. Phase 0.5 resolves all environment tests cleanly prior to Phase 1.
