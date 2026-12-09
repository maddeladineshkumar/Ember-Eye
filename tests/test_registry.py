"""Tests for SQLite active_fire_registry.db schema, FK/CHECK constraints, and Phase 1 contents."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.data.registry import (
    audit_registry,
    connect_registry,
    init_registry,
    insert_conformal_audit,
    replace_patches,
    upsert_experiment_run,
    upsert_normalization_stat,
    upsert_patches,
)
from src.utils.config import REPO_ROOT


def test_registry_constraints_and_audit_failures(tmp_path: Path) -> None:
    db_path = tmp_path / "test_reg.db"
    conn = init_registry(db_path)
    try:
        assert int(conn.execute("PRAGMA foreign_keys;").fetchone()[0]) == 1

        # 1. normalization_stats CHECK (computed_from_split = 'outer_train') and std >= 1e-6
        with pytest.raises(sqlite3.IntegrityError):
            upsert_normalization_stat(
                conn,
                {
                    "fold_id": 0,
                    "stat_profile": "fusioka_3band",
                    "band_name": "B12",
                    "mean": 0.1,
                    "std": 0.05,
                    "min_val": 0.0,
                    "max_val": 1.2,
                    "computed_from_split": "outer_test",
                },
            )

        with pytest.raises(sqlite3.IntegrityError):
            upsert_normalization_stat(
                conn,
                {
                    "fold_id": 0,
                    "stat_profile": "fusioka_3band",
                    "band_name": "B12",
                    "mean": 0.1,
                    "std": 1e-8,
                    "min_val": 0.0,
                    "max_val": 1.2,
                    "computed_from_split": "outer_train",
                },
            )

        upsert_normalization_stat(
            conn,
            {
                "fold_id": 0,
                "stat_profile": "fusioka_3band",
                "band_name": "B12",
                "mean": 0.1,
                "std": 0.05,
                "min_val": 0.0,
                "max_val": 1.2,
                "computed_from_split": "outer_train",
            },
        )

        # 2. conformal_audit FK enforcement and non-empty/claim CHECKs
        base_audit = {
            "audit_id": "a1",
            "run_id": "nonexistent_run",
            "cal_mode": "mondrian_class_conditional_nonempty",
            "eval_unit": "pixel_20m",
            "alpha": 0.10,
            "q_hat_0": 0.25,
            "q_hat_1": 0.30,
            "empirical_coverage": 0.91,
            "empirical_fire_coverage": 0.90,
            "empirical_nonfire_coverage": 0.91,
            "uncertain_fraction": 0.04,
            "empty_fraction": 0.0,
            "raw_empty_rate": 0.01,
            "seamline_uncertain_fraction": 0.12,
            "calfire_uncertain_fraction": 0.15,
            "coverage_claim": "empirical_only_spatial_dependence",
        }
        with pytest.raises(sqlite3.IntegrityError):
            insert_conformal_audit(conn, base_audit)

        art_file = tmp_path / "dummy_metrics.csv"
        art_file.write_text("ok\n", encoding="utf-8")

        upsert_experiment_run(
            conn,
            {
                "run_id": "run_m4_0",
                "model_stage": "M4",
                "model_name": "hybrid_lgbm",
                "outer_fold": 0,
                "status": "completed",
                "config_hash": "0123456789abcdef",
                "seed": 42,
                "hardware_profile": "cpu_tabular_uq",
                "split_manifest_id": "fusioka_24c_5f_seed42_v1",
                "metric_contract_version": "v1.0",
                "micro_f1": 0.80,
                "scene_macro_f1": 0.78,
                "artifact_path": str(art_file),
            },
        )

        bad_empty = dict(base_audit, run_id="run_m4_0", empty_fraction=0.05)
        with pytest.raises(sqlite3.IntegrityError):
            insert_conformal_audit(conn, bad_empty)

        bad_claim = dict(base_audit, run_id="run_m4_0", coverage_claim="finite_sample_guarantee")
        with pytest.raises(sqlite3.IntegrityError):
            insert_conformal_audit(conn, bad_claim)

        good_audit = dict(base_audit, run_id="run_m4_0")
        insert_conformal_audit(conn, good_audit)

        # 3. audit_registry catches stale running rows and has_nan patches
        upsert_experiment_run(
            conn,
            {
                "run_id": "stale_run",
                "model_stage": "M1",
                "model_name": "lgbm",
                "outer_fold": 1,
                "status": "running",
                "config_hash": "0123456789abcdef",
                "seed": 42,
                "hardware_profile": "cpu_tabular_uq",
                "split_manifest_id": "fusioka_24c_5f_seed42_v1",
                "metric_contract_version": "v1.0",
            },
        )
        with pytest.raises(RuntimeError, match="running"):
            audit_registry(conn, repo_root=tmp_path)

        conn.execute("DELETE FROM experiment_runs WHERE run_id = 'stale_run';")
        upsert_patches(
            conn,
            [
                {
                    "patch_id": "bad_p1",
                    "dataset": "fusioka_s2",
                    "tile_id": "T12TUQ",
                    "cluster_id": "C_T12TUQ",
                    "outer_fold": 0,
                    "fire_pixels": 0,
                    "valid_pixels": 65536,
                    "sat_pixels": 0,
                    "has_nan": 1,
                    "has_inf": 0,
                }
            ],
        )
        with pytest.raises(RuntimeError, match="has_nan"):
            audit_registry(conn, repo_root=tmp_path)

        # 4. External dataset contamination and missing fusioka_s2 fold caught by audit_registry
        replace_patches(
            conn,
            [
                {
                    "patch_id": "clean_s2",
                    "dataset": "fusioka_s2",
                    "tile_id": "T12TUQ",
                    "cluster_id": "C_T12TUQ",
                    "outer_fold": 0,
                    "fire_pixels": 1,
                    "valid_pixels": 65536,
                    "sat_pixels": 0,
                    "has_nan": 0,
                    "has_inf": 0,
                }
            ],
        )
        assert int(conn.execute("SELECT COUNT(*) FROM patches;").fetchone()[0]) == 1

        upsert_patches(
            conn,
            [
                {
                    "patch_id": "ext_leak",
                    "dataset": "calfire",
                    "tile_id": "Slater",
                    "cluster_id": None,
                    "outer_fold": 2,
                    "fire_pixels": 0,
                    "valid_pixels": 100,
                    "sat_pixels": 0,
                    "has_nan": 0,
                    "has_inf": 0,
                }
            ],
        )
        with pytest.raises(RuntimeError, match="External dataset contamination"):
            audit_registry(conn, repo_root=tmp_path)

        replace_patches(
            conn,
            [
                {
                    "patch_id": "s2_missing_fold",
                    "dataset": "fusioka_s2",
                    "tile_id": "T12TUQ",
                    "cluster_id": None,
                    "outer_fold": None,
                    "fire_pixels": 0,
                    "valid_pixels": 100,
                    "sat_pixels": 0,
                    "has_nan": 0,
                    "has_inf": 0,
                }
            ],
        )
        with pytest.raises(RuntimeError, match="missing cluster_id or outer_fold"):
            audit_registry(conn, repo_root=tmp_path)

        replace_patches(
            conn,
            [
                {
                    "patch_id": "s2_bad_fire",
                    "dataset": "fusioka_s2",
                    "tile_id": "T12TUQ",
                    "cluster_id": "C_T12TUQ",
                    "outer_fold": 0,
                    "fire_pixels": 200,
                    "valid_pixels": 100,
                    "sat_pixels": 0,
                    "has_nan": 0,
                    "has_inf": 0,
                }
            ],
        )
        with pytest.raises(RuntimeError, match="fire_pixels > valid_pixels"):
            audit_registry(conn, repo_root=tmp_path)
    finally:
        conn.close()


def test_real_phase1_registry_populated_and_clean() -> None:
    db_path = REPO_ROOT / "data" / "active_fire_registry.db"
    assert db_path.is_file()

    conn = connect_registry(db_path)
    try:
        reg_audit = audit_registry(
            conn,
            repo_root=REPO_ROOT,
            require_empty_normalization_stats=False,
        )
        assert reg_audit["foreign_keys_enabled"] is True
        assert reg_audit["nan_inf_patch_rows"] == 0
        assert reg_audit["running_experiment_runs"] == 0
        assert reg_audit["patch_counts_by_dataset"] == {
            "fusioka_s2": 12584,
            "fusioka_seamlines": 1278,
            "calfire": 2148,
        }

        # Verify normalization_stats: either 0 (pre-Phase 2) or exact 15 rows (5 folds x 3 bands, outer_train)
        m2_done = (REPO_ROOT / "outputs" / "tables" / "m2_fold_metrics.csv").is_file()
        if m2_done:
            assert reg_audit["normalization_stats_rows"] == 15
            norm_rows = conn.execute(
                "SELECT fold_id, stat_profile, band_name, std, computed_from_split FROM normalization_stats;"
            ).fetchall()
            assert len(norm_rows) == 15
            assert all(r["stat_profile"] == "fusioka_3band" for r in norm_rows)
            assert all(r["computed_from_split"] == "outer_train" for r in norm_rows)
            assert all(float(r["std"]) >= 1e-6 for r in norm_rows)
        else:
            assert reg_audit["normalization_stats_rows"] in (0, 15)

        # Verify Fusioka S2 aggregate sums and non-null fold/cluster assignments
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS n_total,
                SUM(CASE WHEN valid_pixels > 0 THEN 1 ELSE 0 END) AS n_jointly_valid,
                SUM(fire_pixels) AS total_fire_px,
                SUM(sat_pixels) AS total_sat_px,
                SUM(CASE WHEN outer_fold IS NULL OR cluster_id IS NULL THEN 1 ELSE 0 END) AS missing_split
            FROM patches
            WHERE dataset = 'fusioka_s2';
            """
        ).fetchone()
        assert int(row["n_total"]) == 12584
        assert int(row["n_jointly_valid"]) == 11978
        assert int(row["total_fire_px"]) == 19274
        assert int(row["total_sat_px"]) == 2835
        assert int(row["missing_split"]) == 0

        # External datasets must have NULL outer_fold & cluster_id
        ext_assigned = int(
            conn.execute(
                "SELECT COUNT(*) FROM patches WHERE dataset IN ('fusioka_seamlines', 'calfire') AND (outer_fold IS NOT NULL OR cluster_id IS NOT NULL);"
            ).fetchone()[0]
        )
        assert ext_assigned == 0

        # Spot check sat_pixels on 3 known patches
        for suffix, exp_sat in (("p00028", 18), ("p00049", 18), ("p00050", 11)):
            pid = f"T12TUQ_20200813T181931_20m_stack_{suffix}"
            sat_val = int(
                conn.execute("SELECT sat_pixels FROM patches WHERE patch_id = ?;", (pid,)).fetchone()[0]
            )
            assert sat_val == exp_sat

        # Verify 25 completed B_RULES rows
        runs = conn.execute(
            """
            SELECT model_stage, model_name, outer_fold, status, metric_contract_version, threshold, pr_auc
            FROM experiment_runs
            WHERE model_stage = 'B_RULES';
            """
        ).fetchall()
        assert len(runs) == 25
        assert all(r["model_stage"] == "B_RULES" for r in runs)
        assert all(r["status"] == "completed" for r in runs)
        assert all(r["metric_contract_version"] == "v1.0" for r in runs)
        assert all(r["threshold"] is None and r["pr_auc"] is None for r in runs)

        # If Phase 2 M2 metrics exist, verify all 5 completed M2 outer-fold rows
        if (REPO_ROOT / "outputs" / "tables" / "m2_fold_metrics.csv").is_file():
            m2_runs = conn.execute(
                """
                SELECT outer_fold, status, metric_contract_version, threshold, tuning_split,
                       micro_f1, scene_macro_f1, pr_auc
                FROM experiment_runs
                WHERE model_stage = 'M2';
                """
            ).fetchall()
            assert len(m2_runs) == 5
            assert {int(r["outer_fold"]) for r in m2_runs} == {0, 1, 2, 3, 4}
            assert all(r["status"] == "completed" for r in m2_runs)
            assert all(r["tuning_split"] == "outer_train" for r in m2_runs)
            assert all(r["threshold"] is not None and r["pr_auc"] is not None for r in m2_runs)
    finally:
        conn.close()
