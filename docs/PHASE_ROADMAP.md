# Project Execution Roadmap (Phases `0–6`)

Unified roadmap matching [novelty.md](novelty.md), [exact_implementation.md](exact_implementation.md), and `configs/*.yaml` 1-to-1.

---

## End-to-End Architecture Flow

```
Sentinel-2 20m Core Bands (B12, B11, B8A)
[Fusioka S2 5-Fold 24-Cluster CV | Seamlines 441 OOD | CalFire 233 Analyst Chips]
   │
   ├──► B_RULES  [Local CPU]: Classical Fusioka heuristics (Kato, Liu, Murphy, Voting, Intersection)
   ├──► B_DAFDM  [Colab T4]:  Optional DAFDM-inspired adapted baseline (VGG16 + custom module + BCE 0.50)
   ├──► M1       [Local CPU]: Pure 20m Physics ML (LightGBM & XGBoost on 13 SWIR/Contrast feats)
   ├──► M2       [Colab T4]:  Stage-1 Spatial DL (ResNet18-UNet + Focal-Tversky + inner 4-fold OOF)
   │
   ▼
M4 [Local CPU]: Hybrid DL + ML at Native 20m Pixels (18 feats: 5 DL + 8 SWIR/Sat + 5 Local Contrast/Edge)
   │
   ▼
M5 [Local CPU]: M5a Non-Empty 3-Way Class-Mondrian Conformal Triage ({0} Safe / {0,1} Review / {1} Fire)
              + M5b Disentangled M1 vs M4 3-Group TreeSHAP + Leave-One-Group-Out ΔPR-AUC
```

---

## Milestone Table

| Phase | Title | Compute Tier | Status |
|---|---|---|---|
| **Phase 0** | Environment, Configs & Clean Repo Setup | Local CPU | **Completed** (`pytest` smoke tests passing, `Sen2Fire` legacy archived) |
| **Phase 1** | `Fusioka S2`, `Seamlines`, & `CalFire` Ingestion + 24-Cluster Splits | Local CPU | Pending |
| **Phase 2** | Stage-1 `M2` (`ResNet18-UNet` OOF); optional adapted `B_DAFDM` baseline | Colab T4 (`gpu_t4_fp16`) | Pending |
| **Phase 3** | Native `20 m` Feature Parquet + `M1` & `M4` (`LightGBM`/`XGBoost`) | Local CPU (`cpu_tabular_uq`) | Pending |
| **Phase 4** | Held-Out Transfer (`Seamlines 441` OOD & CalFire zero-shot; analyst review reported at supported units) | Local CPU (`cpu_tabular_uq`) | Pending |
| **Phase 5** | Non-Empty 3-Way Conformal Fire Triage (`M5a`) | Local CPU (`cpu_tabular_uq`) | Pending |
| **Phase 6** | `M1 vs M4` 3-Group `TreeSHAP`, Tables/Figures & Final Thesis Report | Local CPU (`cpu_tabular_uq`) | Pending |
