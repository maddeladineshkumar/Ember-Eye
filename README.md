# Ember-Eye

![Research in Progress](assets/status.svg) ![Sentinel-2 at 20 m](assets/sentinel.svg) ![Deep learning with PyTorch](assets/pytorch.svg) ![Machine learning](assets/trees.svg)

**Detecting active fires from space, one 20-metre pixel at a time**

> [!IMPORTANT]
> **Research in Progress**
>
> Research, experimentation and evaluation are ongoing. The [Phase D report](Finished/FINAL_PROJECT_REPORT.md) closes one benchmark cycle. New experiments are still testing how to catch small fires, limit false alarms and decide which predictions need human review.

[Results](#experimental-results) · [Methods](#how-ember-eye-works) · [Data](#datasets) · [Reproduce the numbers](#reproducibility) · [Research status](#research-status)

A fire can occupy just one or two pixels in a Sentinel-2 image. A detector edge can produce a similar bright signal. Across the primary benchmark, only **19,274 of 741,372,707 valid pixels** carry a fire label. A model that predicts background everywhere would appear nearly perfect by pixel accuracy and miss every fire.

Ember-Eye studies a practical question. **Can a model that sees the surrounding landscape make better decisions when it also has explicit measurements of shortwave infrared light?** The project, called *ConformalFire-MLDL* in the code and reports, compares a spatial neural network, decision trees and a combination of both across geographically separated scenes.

![Detected, missed and falsely flagged fire pixels for each of four South American tiles](assets/ember-eye-holdout.svg)

*On one South America holdout, the U-Net achieved pixel F1 of **0.9009**. One tile, T21LVK, contributed 3,662 of the 4,354 reference fire pixels. On T22MEA the model missed 105 of 291. The [tile counts](Finished/tables/macro_regional_tile_metrics.csv) show why the regional score alone is incomplete.*

## Experimental results

The frozen **D-09** comparison answers two different questions. How consistent are the models across five development folds? How well do they transfer when an entire region is excluded from training? [Decision D-17](docs/DECISIONS.md) retained D-09 after follow-up candidates failed the inner screening criteria. Earlier threshold sweeps and later research pilots are excluded from these tables.

### Five-fold development cross-validation

Earlier outer-fold results informed the decision to widen the tree models’ threshold search. These are **development estimates**. Each score averages five folds equally. The last column sums false-positive pixels across fire-free tiles only.

| Model | Pixel F1 | Pixel IoU | Scene F1 | Scene IoU | AP | 1–2 px IoU | Fire-free FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Murphy rule | 0.7220 | 0.5733 | 0.6309 | 0.5081 | — | 0.1757 | 459 |
| M1 · LightGBM | 0.6898 | 0.5429 | 0.6361 | 0.5238 | 0.8117 | 0.1726 | 787 |
| M1 · XGBoost | 0.6555 | 0.5039 | 0.6197 | 0.4988 | 0.8104 | 0.1355 | 714 |
| **M2 · ResNet18-UNet** | **0.7868** | **0.6615** | **0.6691** | **0.5575** | 0.8364 | 0.1556 | 17 |
| M4 · LightGBM | 0.6788 | 0.5261 | 0.6119 | 0.4968 | 0.8149 | 0.1814 | 449 |
| M4 · XGBoost | 0.6986 | 0.5407 | 0.6249 | 0.5145 | **0.8571** | **0.1827** | 241 |

**The best model depends on the decision.** M2 produced the strongest binary masks. M4 XGBoost ranked fire pixels best by average precision (AP) and achieved better overlap on tiny fires. That advantage came with more false alarms on fire-free tiles. Murphy, the strongest rule by mean F1, also beat both hybrids on mean F1.

M2’s fold F1 varied substantially, with a standard deviation of **0.1250**. Pooling all pixel counts before scoring gives **0.8144 F1** and **0.6870 IoU**. Large fires have more influence on those pooled scores.

[Per-fold evidence](Finished/tables/phase3_model_comparison_fold.csv) · [All models, including Kato, Liu, Voting and Intersection](Finished/tables/phase3_model_comparison_summary.csv) · [Scoring code](src/eval/metrics.py)

### South America geographic holdout

A separate run trained and tuned on **22 tiles** and evaluated once on **four held-out tiles**. The nearest train and test tile centres were **5,873.47 km** apart. These tiles were independent of fitting and threshold selection for this run, although the same geography appears in development CV. This is a single regional sensitivity check.

| Model | Pixel F1 | Pixel IoU | Scene F1 | AP | 1–2 px IoU | All FP pixels |
|---|---:|---:|---:|---:|---:|---:|
| M1 · LightGBM | 0.8149 | 0.6877 | 0.7540 | 0.8748 | 0.2825 | 583 |
| M1 · XGBoost | 0.8317 | 0.7119 | 0.7659 | 0.9057 | 0.2626 | 530 |
| **M2 · ResNet18-UNet** | **0.9009** | **0.8197** | **0.7982** | **0.9507** | 0.1965 | **416** |
| M4 · LightGBM | 0.8514 | 0.7413 | 0.7564 | 0.8526 | **0.2842** | 856 |
| M4 · XGBoost | 0.8363 | 0.7186 | 0.7376 | 0.8986 | 0.2294 | 1,112 |

M2 detected **3,910** fire pixels and missed **444**. All **416** false positives occurred on tiles that also contained fires. The sole fire-free tile, T19FDA, had **zero** false positives. Scene F1 gives each of the three fire-bearing tiles equal weight.

[Regional scores](Finished/tables/macro_regional_summary.csv) · [Training provenance](Finished/tables/macro_regional_provenance.json) · [Tile assignments and coordinates](Finished/tables/fusioka_24c_5f_seed42_v1_tile_folds.csv)

<details>
<summary>How to read the metrics and compare fire sizes</summary>

A true positive (TP) is a correctly detected fire pixel. FP counts false alarms and FN counts missed fire pixels.

$$
F_1 = \frac{2TP}{2TP+FP+FN} \qquad
\mathrm{IoU} = \frac{TP}{TP+FP+FN}
$$

Intersection over Union (IoU) measures overlap between the predicted and reference fire masks. AP summarizes precision across recall levels as the cutoff changes. Fixed binary rules have no score ranking here. The evaluation groups connected fire pixels using eight neighbours and reports IoU separately for 1–2, 3–10 and more than 10 pixels.

![Development scores by fire size and variation across folds](Finished/figures/phase3_size_stratified_and_fold_variability.png)

*The smallest fires expose a weakness hidden by the overall F1 score. Compare the size groups alongside the variation across geographic folds.*

</details>

### Transfer without fine-tuning

Each row averages the five M2 fold models on the same external data. The reference labels and units differ across rows.

| Test | Question | M2 result |
|---|---|---:|
| [Seamlines](Finished/tables/phase4_seamlines_fold_metrics.csv) | How often do detector edges trigger false alarms? | 1.06 FP pixels per million valid pixels |
| [CalFire rule masks](Finished/tables/phase4_calfire_rule_mask_fold_metrics.csv) | How closely do predicted pixels match the supplied SWIR rule on 432 test chips? | 0.6773 pixel F1 |
| [CalFire analyst review](Finished/tables/phase4_calfire_analyst_review_fold_metrics.csv) | How often does the chip decision agree with an analyst on 233 reviewed chips? | 0.8567 chip agreement |

Analyst agreement cannot establish pixel-level accuracy. The rule masks also depend on the same spectral bands used by the models. Both limitations matter when interpreting transfer from raw L1C imagery to stretched L2A imagery.

## How Ember-Eye works

```mermaid
flowchart TD
    A["Sentinel-2 B12, B11, B8A at 20 m"] --> B["Mask missing data and flag saturation"]
    B --> C["Split by geographic cluster"]
    C --> D["Outer training tiles"]
    C --> E["Held-out tiles"]
    D --> F["Four inner folds of ResNet18-UNet"]
    D --> G["Eight spectral and five texture features"]
    G --> H["M1 physics trees"]
    F --> I["Five out-of-fold spatial features"]
    I --> J["M4 stacked trees"]
    G --> J
    F --> K["M2 ensemble"]
    H --> L["Freeze models and training-selected cutoffs"]
    J --> L
    K --> L
    E --> M["Predict held-out pixels"]
    L --> M
    M --> N["Score masks, ranking and false alarms"]
    D --> O["Separate nested M4 calibration"]
    O --> P["M5a triage on held-out scores"]
    E --> P
    H --> Q["M5b TreeSHAP and group ablations"]
    J --> Q
```

1. **Preserve the signal.** [Preprocessing](src/data/radiometry.py) reads two shortwave infrared bands (B12, B11) and narrow near-infrared (B8A). It flags invalid and saturated pixels before scaling L1C digital numbers by 10,000. Values above one survive. Right-angle rotations and flips preserve single-pixel targets.
2. **Separate geography.** [The split builder](src/data/splits.py) groups 26 tiles into 24 clusters. Two linked tile pairs stay together. Five outer folds assess transfer. Four inner folds within each training partition generate predictions for tiles excluded from the corresponding network fit.
3. **Learn spatial context.** [M2](src/models/m2_unet.py) uses a ResNet18 encoder and U-Net decoder with focal and Tversky losses. The four inner models supply an ensemble prediction for outer-test imagery.
4. **Test the value of stacking.** [M1](configs/m1_tabular.yaml) uses 13 features including band ratios, differences, saturation and local contrast. [M4](configs/m4_hybrid.yaml) adds probability, logit, entropy, a 3×3 mean and a 9×9 maximum from M2. [LightGBM and XGBoost](src/models/tabular_gbdt.py) train on sampled pixels. Tree counts and cutoffs are selected inside the training partition.

### Which pixels need review?

[M5a](src/uq_xai/conformal.py) uses a [separate nested calibration run](Finished/tables/phase5_m5a_provenance.json) for M4. For candidate label $y$, the nonconformity score is $1-\hat p_y(x)$. Labels passing the calibrated cutoff form a set. A single label gives **background** or **fire**. Both labels trigger **review**, as does an initially empty set.

The [fold audit](Finished/tables/phase5_m5a_fold_metrics.csv) records zero empty sets after routing. That is a property of the decision rule. The raw empty rate and review workload show how often the model needs help. Spatial dependence and distribution shift limit coverage claims to empirical observations.

### Which features contribute?

[M5b](src/uq_xai/grouped_shap.py) groups TreeSHAP contributions into spectral physics, local texture and neural context where available. The [largest log-odds reconstruction error](Finished/tables/phase6_m5b_additivity_residuals.csv) was $9.80\times10^{-6}$, within the $10^{-4}$ tolerance.

[Retraining after removing each group](Finished/tables/phase6_m5b_logo_ablation_summary.csv) reveals a useful surprise. Removing neural context lowered M4 XGBoost mean AP from **0.8571 to 0.7954**. Removing local texture raised it to **0.8746**. Correlated features can contribute to a fitted prediction even when a retrained model performs well without them. These development ablations do not establish causality.

<details>
<summary>View the uncertainty and explanation diagnostics</summary>

![Conformal coverage, review and empty-set diagnostics](Finished/figures/phase5_m5a_triage_diagnostics.png)

*Read coverage alongside the share of pixels and patches sent for review.*

![Grouped TreeSHAP comparison for physics and hybrid models](Finished/figures/phase6_m5b_treeshap_m1_vs_m4.png)

*The M1 versus M4 comparison shows how attribution changes when the trees receive spatial predictions.*

</details>

## Datasets

| Dataset and citation | Geographic coverage | Verified inventory | Resolution | Role |
|---|---|---|---|---|
| [Fusioka et al., IEEE J-STARS (2024)](https://doi.org/10.1109/JSTARS.2024.3436811) | 26 Sentinel-2 tiles across multiple continents | 12,584 patches, 11,983 with nonzero signal, 11,978 jointly valid | 20 m · L1C | Training, inner validation, development CV and regional holdout |
| [Fusioka et al., IEEE GRSL (2024)](https://doi.org/10.1109/LGRS.2024.3443775) | Multi-tile detector-edge scenes | 1,278 patches | 20 m · L1C | External false-alarm test only |
| [Mitra et al., Data in Brief (2026)](https://doi.org/10.1016/j.dib.2026.113357) | 25 California fires | 2,148 chips, including 432 test chips and 233 reviewed test chips | 20 m · stretched L2A | External transfer only |

[Ingestion manifest](Finished/tables/dataset_manifest.csv) · [CalFire partitions](outputs/tables/calfire_partition_audit.csv) · [Data layout and radiometry](docs/DATABASE_AND_DATA_SPEC.md)

## Research status

| Status | Scope |
|---|---|
| **Completed and verified** | D-09 benchmark, regional holdout, external tests, nested triage and grouped attribution in the [Phase D evidence package](Finished/README.md). |
| **In progress** | Later development studies compare residual trees, replay of difficult background examples and weighted fusion of neural and tree scores. Global weighting is the current fusion candidate. Adaptive weighting failed the full selection criteria. |
| **Planned** | Complete geographic validation of the new fusion candidate, verify it on independent imagery and repeat attribution and review-workload analysis for that model. |

The later experiments reuse previously inspected geography. Their preliminary comparisons cannot replace the regional benchmark. Additional regions, independent pixel annotations and explicit limits on reviewer workload would help determine whether better tiny-fire detection justifies additional false alarms.

## Reproducibility

### Check the headline result without a GPU

From the repository root, run this with Python 3. It reads the four saved M2 tile rows and recomputes the regional scores without imagery, weights or third-party packages.

```python
import csv
from pathlib import Path

path = Path("Finished/tables/macro_regional_tile_metrics.csv")
with path.open(newline="") as source:
    tiles = [r for r in csv.DictReader(source) if r["model_stage"] == "M2"]
assert len(tiles) == len({r["tile_id"] for r in tiles}) == 4
tp, fp, fn = (sum(int(r[k]) for r in tiles) for k in ("tp", "fp", "fn"))
assert (tp, fp, fn) == (3910, 416, 444)
print(f"F1 = {2*tp/(2*tp+fp+fn):.4f}, IoU = {tp/(tp+fp+fn):.4f}")
```

Expected output is `F1 = 0.9009, IoU = 0.8197`.

<details>
<summary>Set up the environment and run the training and evaluation stages</summary>

Use a fresh working copy to protect existing research outputs. The reference environment uses Python 3.11 and [uv.lock](uv.lock). The [execution guide](docs/ENVIRONMENT_AND_EXECUTION_GUIDE.md) describes CUDA setup for a T4 GPU and CPU execution for tabular stages.

```bash
uv sync --locked --python 3.11
source .venv/bin/activate
python -m src.utils.preflight
python -m pytest -q tests/test_metrics_and_b_rules.py -k 'not single_patch'
```

Obtain the datasets under their source terms. Extract the original layouts under the paths in [base.yaml](configs/base.yaml).

- `data/raw/fusioka_s2/` contains `gdal_croped_full/` and `scenes/`.
- `data/raw/fusioka_seamlines/` contains `gdal_patches_441/` and `gdal_algorithms_441/`.
- `data/raw/calfire_s2_25fires/` contains images, masks, partitions and analyst review files.

Run the stages in order. Ingestion builds the registry and geographic splits. Check the counts against the manifest before training. Preserve the M2 out-of-fold and external predictions for the downstream stages.

```bash
python -m src.data.ingest
python -m src.data.normalization
python -m src.eval.b_rules
python -m src.models.m2_unet
python -m src.features.build_parquet
python -m src.models.tabular_gbdt
python -m src.eval.reporting
python -m src.eval.phase4_external
```

The regional experiment retrains separately. Run it only to replicate the frozen protocol. Using its scores to tune a new model would compromise the evaluation.

```bash
python -m src.eval.macro_regional
```

These commands start new runs and write local artifacts. For a historical replication, match seed 42, split `fusioka_24c_5f_seed42_v1`, metric contract v1.0 and the [report’s configuration hashes](Finished/FINAL_PROJECT_REPORT.md). Current development code can differ from the original run. The [nested M5 rebuild](src/uq_xai/clean_rebuild.py) has its own training requirements. The saved tables are the shortest route to auditing the reported values.

</details>

## Technology and reading guide

| Area | Tools |
|---|---|
| Programming and numerical computing | Python, NumPy, SciPy |
| Deep learning | PyTorch, torchvision, segmentation-models-pytorch |
| Machine learning and evaluation | LightGBM, XGBoost, scikit-learn, pytest |
| Imagery and data processing | tifffile, Pillow, pandas, PyArrow, Parquet, SQLite |
| Explainability and visualization | TreeSHAP, SHAP, Matplotlib |

- **Research rationale** — [Research questions](docs/novelty.md) · [Journal comparisons](docs/IEEE_ELSEVIER_BASE_PAPER_AND_NOVELTY.md) · [Literature guide](docs/READING_GUIDE.md)
- **Engineering** — [Implementation specification](docs/exact_implementation.md) · [Experiment design](docs/PIPELINE_AND_EXPERIMENTS.md) · [Documentation index](docs/README.md)
- **Evidence** — [Report](Finished/FINAL_PROJECT_REPORT.md) · [Tables](Finished/tables/README.md) · [Figures](Finished/figures/README.md) · [Protocol decisions](docs/DECISIONS.md)

The project builds on the Sentinel-2 datasets credited above, the [U-Net architecture](https://arxiv.org/abs/1505.04597), [residual learning](https://arxiv.org/abs/1512.03385) and [tree-based explanations](https://arxiv.org/abs/1802.03888). The opening chart uses aggregate project measurements. The remaining figures come from the Phase D report.

## Author

**M. Dinesh Kumar**<br>
B.Tech in Artificial Intelligence and Data Science · Amrita Vishwa Vidyapeetham<br>
[GitHub](https://github.com/maddeladineshkumar) · [LinkedIn](https://www.linkedin.com/in/maddeladineshkumar/)
