# Dataset, Leakage Audit & Data Engineering Specification — AMDR-HN v2

> **Verification Status:** All counts, file sizes, HTTP checks, leakage matrices, and MGRS Haversine distances below are **`[VERIFIED]`** against `tl_l8_s2`, `hybrid`, and `seamlines` CSVs/scripts and `CalFire S2-25Fires`. Local pixel inspection remains **`[PENDING Phase 1]`** (`data/` is empty; `0` GeoTIFF bytes downloaded).

---

## 1. Benchmark Suite Overview (`47` Independent Wildfire Events)

| Track | Dataset & Citation | Scale & Acquisition | Radiometric Level & Channels | Human Reference Labels | Storage & Split Protocol |
|---|---|---|---|---|---|
| **Track A (Primary CV)** | **Fusioka Sentinel-2 Active-Fire** (`Fusioka et al., IEEE J-STARS 2024a`, `10.1109/jstars.2024.3436811`) | `26` MGRS tiles (`22` fire + `4` zero-fire), **`12,584`** `256×256` patches, **`11,983`** valid (`max_val_swir_nir > 0`), **`387`** fire patches, **`19,274`** `mask1` px (`~0.024%` pos px) | S2 **L1C `uint16` DN** (`20 m` `B5,B6,B7,B8A,B11,B12` + `10 m` down/resampled bands per full scene; verify exact GeoTIFF layout in Phase 1) | Human specialist consensus **`mask1`** + heuristic masks (`Kato`, `Liu`, `Murphy`) + `Voting`, `Intersection` | **`14.76 GB`** zip (`14,756,165,750 B`). **5-Fold Cluster-Disjoint (`24` clusters) + `1,000 km` macro check** |
| **Track B (External Validation)** | **CalFire S2-25Fires** (`Mitra et al., Data in Brief 2026`, `10.1016/j.dib.2026.113357`, `Zenodo 22713948`) | **`25`** California wildfires (`Jul 2020–Aug 2026`), **`2,148`** `512×512` chips, **`841`** rule-fire chips (`0.0766%` pos px) | S2 **L2A** linear-stretched **`uint8`** (`[B12, B11, B8A]` clipped `[0..0.60, 0..0.50, 0..0.45]`) | **Mask-blind human audit on `233` test chips** (`0=bg, 1=fire, 255=ignore`) across `4` held-out test fires | **`893.65 MiB`**. Strict isolation from Fusioka L1C raw batches (`B1` native + `B2` stretch-matched zero-shot transfer) |
| **Track C (OOD Parallax)** | **Fusioka S2 Seamlines** (`Fusioka et al., IEEE GRSL 2024b`, `10.1109/lgrs.2024.3443775`) | **`441`** `256×256` Sentinel-2 granule seamline patches | Same S2 **L1C** radiometry along detector overlap boundaries | Seamline ground-truth annotations | **`422.16 MB`** (`422,163,491 B`). **Strictly held-out zero-fine-tuning OOD test** |
| **Excluded (Scoped Out)** | `SEN2FIRE` (`4` AUS burn+hotspot scenes), `Land8Fire` (`59.47 GB`, broken kfolds Drive ID), `THRawS` (`136.6 GiB` L0 raw packets) | Wrong target (`SEN2FIRE` burned polygons) or incompatible disk (`60–137 GB` > `120 GB` free) | — | — | Permanently excluded from training & primary metrics |

---

## 2. Complete Verified Tile & Skew Profile (Fusioka S2 `masks_fire_pixel.csv`)

1. **Severe Long-Tail Concentration `[VERIFIED]`:** Top-4 tiles carry **`13,081 / 19,274` (`67.87%`)** of all `mask1` fire pixels:
   - `T49WFM` (`4,681 px`, `24.29%`, `10` fire patches), `T21LVK` (`3,662 px`, `19.00%`, `12` fp), `T39TWN` (`2,983 px`, `15.48%`, `2` fp), `T30SUG` (`1,755 px`, `9.11%`, `60` fp).
   - **Scattered Small-Fire Contrast (`T36LWL`):** Tile `T36LWL` contains **`107` fire patches (`27.65%` of all fire patches)** yet only **`765` pixels (`3.97%`, mean `7.1 px`/patch)** — proving why global micro-IoU hides small-fire failure unless **scene-macro IoU** and **connected-component size IoU** are reported!
2. **Zero-Fire Clutter Tiles (`4` tiles, `0` fire px):** `T19FDA` (`470` valid / `484`), `T43TGH` (`484/484`), `T21WXU` (`484/484`), `T30PYB` (`288/484`). Crucial for unbiased scene-level commission testing.
3. **5-Tile Subset Used in Fusioka `manual_annotation_5folds` (`tl_l8_s2`):** `T30SUG`, `T20JQR`, `T55HGV`, `T36LWL`, `T35ULR` hold `245 / 387` (`63.31%`) of fire patches (`3,324 px = 17.25%` of fire px); the remaining `21` scenes (`10,164` patches) formed Fusioka's fixed `results_5folds.ipynb` test set.

---

## 3. Spatial & Swath Proximity Audit (`Correction to v1 Docs`)

**Refutation of v1 Distance Claim `[VERIFIED]`:** `docs/DATASET_AND_DATA_SPEC.md` erroneously stated that outside `{T52VFQ, T52WES}` (`223.1 km`) and `{T39TWN, T39UXT}` (`509.8 km`), all remaining pairs were `>= 1,650 km` apart. Exact MGRS 100 km grid-center WGS84 Haversine distances prove **9 pairs fall in `757–1,612 km`**:

| Closest Pairs (`MGRS Center Distance`) | Distance (`km`) | Shared Swath Timestamp (`If Any`) | Grouping Rule (`v2`) |
|---|---|---|---|
| `T52WES – T52VFQ` (Yakutia, Russia) | **`223.1 km`** | — | **Locked Cluster C1** (`24`-cluster & `1,000 km`) |
| `T39TWN – T39UXT` (W. Kazakhstan / Ural) | **`509.8 km`** | **`20200823T072619`** (`shared pass`) | **Locked Cluster C2** (`24`-cluster & `1,000 km`) |
| `T36LWL – T37MCM` (Malawi / Tanzania) | **`757.0 km`** | — | **Merged in `1,000 km` Macro-Block Sensitivity** |
| `T49WFM – T52WES` (Siberia) | **`761.4 km`** | — | **Merged in `1,000 km` Macro-Block Sensitivity** |
| `T49WFM – T52VFQ` (Siberia) | **`901.2 km`** | — | **Merged in `1,000 km` Macro-Block Sensitivity** |
| `T39TWN – T37TEN` (Steppe / Black Sea) | **`902.3 km`** | — | **Merged in `1,000 km` Macro-Block Sensitivity** |
| `T21LVK – T22MEA` (Brazil Cerrado/Amazon) | **`972.2 km`** | — | **Merged in `1,000 km` Macro-Block Sensitivity** |
| `T37TEN – T39UXT`, `T37TEN – T35ULR` | `1,091–1,121 km` | — | Eurasia corridor check |
| `T30SUG – T30UYC`, `T19FDA – T20JQR`, `T37MCM – T38SPA – T39TWN – T39UXT` | `>= 1,650 km` | `20200821T105631`, `20200827T141049`, `20200823T072619` | Cross-orbit timestamp correlation check |

**Protocol for Leakage-Free Splits (`v2`):**
1. **Exposed Fusioka Bugs Fixed:** Never load `hybrid/sentinel_extracted_folds.csv` (`57,330` rows, `26/26` tiles overlapped in train/val/test) or `seamlines/generate_folds.py` (`KFold(shuffle=True)` on seamlines).
2. **Primary Split (`5`-Fold Cluster-Disjoint, `24` clusters):** Lock `{T52VFQ, T52WES}` and `{T39TWN, T39UXT}` together; greedily stratify remaining `22` clusters across `5` outer folds balancing **(i) total `mask1` fire pixels**, **(ii) fire-patch count (`T36LWL`, `T30SUG`)**, and **(iii) the `4` zero-fire tiles** (~`1` zero-fire tile in Folds 1–4; Fold 5 evaluates overall specificity on background patches of low-fire tiles). Inner validation uses a **tile-disjoint `1`-cluster/fold (`~4` tiles) carve-out strictly inside the outer train split**!
3. **Macro-Regional Sensitivity Check (`>= 1,000 km` blocks):** Re-run the primary comparison holding out entire `1,000 km` macro-regions (Siberia `{T49WFM, T52WES, T52VFQ}` or Brazil `{T21LVK, T22MEA}`) to verify models do not overfit continental biomes.

---

## 4. CalFire `S2-25Fires` Integration Specification (`Track B`)
- **Dataset Layout `[VERIFIED]`:** `Zenodo 22713948` (`893.65 MiB`). Uses Sentinel-2 **L2A** (`B12, B11, B8A`) linearly stretched to `uint8` (`[0, 0.60]`, `[0, 0.50]`, `[0, 0.45]`). `841` rule-fire chips; incident-disjoint split:
  - **Train (`18` fires):** remaining fires; **Val (`3` fires):** `Castle, McCash, Bobcat`; **Test (`4` fires, `233` mask-blind human-reviewed chips):** `Slater, Hopkins, CALDWELL, Windy`.
- **Two Strict Rules:**
  1. **Zero Mixed-Distribution Training:** Never concatenate CalFire `uint8 L2A` batches with Fusioka `uint16 L1C` batches.
  2. **Clean Radiometric Alignment (`Track B2`):** When evaluating Fusioka-trained models zero-shot on CalFire `233` chips, render Fusioka inference patches identically through `clip(R_B12 / 0.60, 0, 1)`, `clip(R_B11 / 0.50, 0, 1)`, `clip(R_B8A / 0.45, 0, 1)` during that dedicated transfer run!
