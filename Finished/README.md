# ConformalFire-MLDL — Finished Project Handoff

This folder is the readable handoff for the completed Phase 0–6 project. It brings the architecture, procedure, verified results, figures, and important limitations together in one place. It is based on the saved project outputs and closeout records as of **11 December 2026**.

## Start here

- [Final project report](FINAL_PROJECT_REPORT.md) — project summary, architecture, procedure, model selection, results, paper comparison, and remaining limitations.
- [Result tables](tables/README.md) — curated CSV tables copied from the verified experiment outputs.
- [Result figures](figures/README.md) — phase-by-phase plots copied from the experiment outputs.

## Main finding

The project is complete through Phases 0–6. The ResNet18 U-Net (M2) is the strongest current thresholded segmenter. The LightGBM/XGBoost hybrid (M4) has a higher PR-AUC for XGBoost, but substantially lower F1 and precision at its selected operating point. Therefore, this report presents the hybrid as an evaluated, useful research component—not as a demonstrated improvement over M2.

## Reading the numbers

Every score is tied to its evaluation unit and reference labels. Fusioka CV, Seamlines false-alarm evaluation, CalFire rule-mask agreement, and the separate CalFire analyst review are distinct tracks and should not be combined into a single score. See the report’s evaluation notes before quoting any result.

The original source tables and figures remain in `../outputs/`. This handoff contains copies of the key report artifacts; it does not replace or modify the source results.
