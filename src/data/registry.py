"""SQLite active-fire registry initialization, population, run logging, and auditing."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.utils.config import REPO_ROOT, resolve_repo_path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS patches (
    patch_id TEXT PRIMARY KEY,
    dataset TEXT NOT NULL CHECK (dataset IN ('fusioka_s2', 'fusioka_seamlines', 'calfire')),
    tile_id TEXT NOT NULL,
    cluster_id TEXT,
    outer_fold INTEGER CHECK (outer_fold IS NULL OR (outer_fold BETWEEN 0 AND 4)),
    fire_pixels INTEGER NOT NULL CHECK (fire_pixels >= 0),
    valid_pixels INTEGER NOT NULL CHECK (valid_pixels >= 0),
    sat_pixels INTEGER NOT NULL CHECK (sat_pixels >= 0),
    has_nan INTEGER NOT NULL CHECK (has_nan IN (0, 1)),
    has_inf INTEGER NOT NULL CHECK (has_inf IN (0, 1)),
    verified_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_patches_dataset_fold ON patches(dataset, outer_fold);
CREATE INDEX IF NOT EXISTS idx_patches_tile ON patches(tile_id);

CREATE TABLE IF NOT EXISTS normalization_stats (
    fold_id INTEGER NOT NULL CHECK (fold_id BETWEEN 0 AND 4),
    stat_profile TEXT NOT NULL,
    band_name TEXT NOT NULL,
    mean REAL NOT NULL,
    std REAL NOT NULL CHECK (std >= 1.0e-6),
    min_val REAL NOT NULL,
    max_val REAL NOT NULL,
    computed_from_split TEXT NOT NULL CHECK (computed_from_split = 'outer_train'),
    PRIMARY KEY (fold_id, stat_profile, band_name)
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id TEXT PRIMARY KEY,
    model_stage TEXT NOT NULL CHECK (model_stage IN ('B_RULES', 'B_DAFDM', 'M1', 'M2', 'M4', 'M5')),
    model_name TEXT NOT NULL,
    outer_fold INTEGER CHECK (outer_fold IS NULL OR (outer_fold BETWEEN 0 AND 4)),
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    config_hash TEXT NOT NULL,
    seed INTEGER NOT NULL,
    hardware_profile TEXT NOT NULL,
    split_manifest_id TEXT NOT NULL,
    metric_contract_version TEXT NOT NULL,
    threshold REAL,
    threshold_selection_method TEXT,
    tuning_split TEXT,
    micro_precision REAL,
    micro_recall REAL,
    micro_f1 REAL,
    micro_iou REAL,
    scene_macro_f1 REAL,
    scene_macro_iou REAL,
    pr_auc REAL,
    iou_tiny_1_2px REAL,
    iou_small_3_10px REAL,
    iou_large_gt_10px REAL,
    seamline_fp_rate REAL,
    calfire_rule_mask_f1 REAL,
    calfire_rule_mask_iou REAL,
    calfire_review_chip_agreement REAL,
    calfire_review_component_agreement REAL,
    artifact_path TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conformal_audit (
    audit_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    cal_mode TEXT NOT NULL CHECK (
        cal_mode IN ('marginal_nonempty_triage', 'mondrian_class_conditional_nonempty')
    ),
    eval_unit TEXT NOT NULL CHECK (
        eval_unit IN ('pixel_20m', 'patch_256', 'cluster_scene_macro')
    ),
    alpha REAL NOT NULL CHECK (alpha > 0.0 AND alpha < 1.0),
    q_hat_0 REAL NOT NULL,
    q_hat_1 REAL NOT NULL,
    empirical_coverage REAL,
    empirical_fire_coverage REAL,
    empirical_nonfire_coverage REAL,
    uncertain_fraction REAL,
    empty_fraction REAL NOT NULL CHECK (empty_fraction = 0.0),
    raw_empty_rate REAL,
    seamline_uncertain_fraction REAL,
    calfire_uncertain_fraction REAL,
    coverage_claim TEXT NOT NULL CHECK (coverage_claim = 'empirical_only_spatial_dependence'),
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES experiment_runs(run_id) ON DELETE RESTRICT
);
"""

REQUIRED_TABLES = ("patches", "normalization_stats", "experiment_runs", "conformal_audit")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect_registry(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite registry connection with `PRAGMA foreign_keys = ON` enforced."""
    resolved = Path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    fk_state = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    if int(fk_state) != 1:
        conn.close()
        raise RuntimeError("Failed to enable SQLite PRAGMA foreign_keys = ON")
    return conn


def init_registry(db_path: str | Path) -> sqlite3.Connection:
    """Initialize SQLite registry schema and return open FK-enabled connection."""
    conn = connect_registry(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.commit()
    return conn


def upsert_patches(conn: sqlite3.Connection, rows: Sequence[dict[str, Any]]) -> int:
    """Insert or update patch metadata rows inside a single atomic transaction."""
    sql = """
    INSERT INTO patches (
        patch_id, dataset, tile_id, cluster_id, outer_fold,
        fire_pixels, valid_pixels, sat_pixels, has_nan, has_inf, verified_at
    ) VALUES (
        :patch_id, :dataset, :tile_id, :cluster_id, :outer_fold,
        :fire_pixels, :valid_pixels, :sat_pixels, :has_nan, :has_inf, :verified_at
    )
    ON CONFLICT(patch_id) DO UPDATE SET
        dataset = excluded.dataset,
        tile_id = excluded.tile_id,
        cluster_id = excluded.cluster_id,
        outer_fold = excluded.outer_fold,
        fire_pixels = excluded.fire_pixels,
        valid_pixels = excluded.valid_pixels,
        sat_pixels = excluded.sat_pixels,
        has_nan = excluded.has_nan,
        has_inf = excluded.has_inf,
        verified_at = excluded.verified_at;
    """
    formatted = [
        {
            "patch_id": str(r["patch_id"]),
            "dataset": str(r["dataset"]),
            "tile_id": str(r["tile_id"]),
            "cluster_id": r.get("cluster_id"),
            "outer_fold": None if r.get("outer_fold") is None else int(r["outer_fold"]),
            "fire_pixels": int(r["fire_pixels"]),
            "valid_pixels": int(r["valid_pixels"]),
            "sat_pixels": int(r["sat_pixels"]),
            "has_nan": int(bool(r["has_nan"])),
            "has_inf": int(bool(r["has_inf"])),
            "verified_at": str(r.get("verified_at") or utc_now_iso()),
        }
        for r in rows
    ]
    with conn:
        conn.executemany(sql, formatted)
    return len(formatted)


def replace_patches(conn: sqlite3.Connection, rows: Sequence[dict[str, Any]]) -> int:
    """Atomically replace all rows in `patches` with the newly verified inventory."""
    sql = """
    INSERT INTO patches (
        patch_id, dataset, tile_id, cluster_id, outer_fold,
        fire_pixels, valid_pixels, sat_pixels, has_nan, has_inf, verified_at
    ) VALUES (
        :patch_id, :dataset, :tile_id, :cluster_id, :outer_fold,
        :fire_pixels, :valid_pixels, :sat_pixels, :has_nan, :has_inf, :verified_at
    );
    """
    formatted = [
        {
            "patch_id": str(r["patch_id"]),
            "dataset": str(r["dataset"]),
            "tile_id": str(r["tile_id"]),
            "cluster_id": r.get("cluster_id"),
            "outer_fold": None if r.get("outer_fold") is None else int(r["outer_fold"]),
            "fire_pixels": int(r["fire_pixels"]),
            "valid_pixels": int(r["valid_pixels"]),
            "sat_pixels": int(r["sat_pixels"]),
            "has_nan": int(bool(r["has_nan"])),
            "has_inf": int(bool(r["has_inf"])),
            "verified_at": str(r.get("verified_at") or utc_now_iso()),
        }
        for r in rows
    ]
    with conn:
        conn.execute("DELETE FROM patches;")
        conn.executemany(sql, formatted)
    return len(formatted)


def upsert_normalization_stat(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    """Insert or update a single fold normalization row (enforces outer_train and std>=1e-6)."""
    sql = """
    INSERT INTO normalization_stats (
        fold_id, stat_profile, band_name, mean, std, min_val, max_val, computed_from_split
    ) VALUES (
        :fold_id, :stat_profile, :band_name, :mean, :std, :min_val, :max_val, :computed_from_split
    )
    ON CONFLICT(fold_id, stat_profile, band_name) DO UPDATE SET
        mean = excluded.mean,
        std = excluded.std,
        min_val = excluded.min_val,
        max_val = excluded.max_val,
        computed_from_split = excluded.computed_from_split;
    """
    with conn:
        conn.execute(sql, row)


def upsert_experiment_run(conn: sqlite3.Connection, run: dict[str, Any]) -> None:
    """Insert or update an `experiment_runs` record inside a transaction."""
    sql = """
    INSERT INTO experiment_runs (
        run_id, model_stage, model_name, outer_fold, status, config_hash, seed,
        hardware_profile, split_manifest_id, metric_contract_version, threshold,
        threshold_selection_method, tuning_split, micro_precision, micro_recall,
        micro_f1, micro_iou, scene_macro_f1, scene_macro_iou, pr_auc,
        iou_tiny_1_2px, iou_small_3_10px, iou_large_gt_10px, seamline_fp_rate,
        calfire_rule_mask_f1, calfire_rule_mask_iou, calfire_review_chip_agreement,
        calfire_review_component_agreement, artifact_path, created_at
    ) VALUES (
        :run_id, :model_stage, :model_name, :outer_fold, :status, :config_hash, :seed,
        :hardware_profile, :split_manifest_id, :metric_contract_version, :threshold,
        :threshold_selection_method, :tuning_split, :micro_precision, :micro_recall,
        :micro_f1, :micro_iou, :scene_macro_f1, :scene_macro_iou, :pr_auc,
        :iou_tiny_1_2px, :iou_small_3_10px, :iou_large_gt_10px, :seamline_fp_rate,
        :calfire_rule_mask_f1, :calfire_rule_mask_iou, :calfire_review_chip_agreement,
        :calfire_review_component_agreement, :artifact_path, :created_at
    )
    ON CONFLICT(run_id) DO UPDATE SET
        model_stage = excluded.model_stage,
        model_name = excluded.model_name,
        outer_fold = excluded.outer_fold,
        status = excluded.status,
        config_hash = excluded.config_hash,
        seed = excluded.seed,
        hardware_profile = excluded.hardware_profile,
        split_manifest_id = excluded.split_manifest_id,
        metric_contract_version = excluded.metric_contract_version,
        threshold = excluded.threshold,
        threshold_selection_method = excluded.threshold_selection_method,
        tuning_split = excluded.tuning_split,
        micro_precision = excluded.micro_precision,
        micro_recall = excluded.micro_recall,
        micro_f1 = excluded.micro_f1,
        micro_iou = excluded.micro_iou,
        scene_macro_f1 = excluded.scene_macro_f1,
        scene_macro_iou = excluded.scene_macro_iou,
        pr_auc = excluded.pr_auc,
        iou_tiny_1_2px = excluded.iou_tiny_1_2px,
        iou_small_3_10px = excluded.iou_small_3_10px,
        iou_large_gt_10px = excluded.iou_large_gt_10px,
        seamline_fp_rate = excluded.seamline_fp_rate,
        calfire_rule_mask_f1 = excluded.calfire_rule_mask_f1,
        calfire_rule_mask_iou = excluded.calfire_rule_mask_iou,
        calfire_review_chip_agreement = excluded.calfire_review_chip_agreement,
        calfire_review_component_agreement = excluded.calfire_review_component_agreement,
        artifact_path = excluded.artifact_path,
        created_at = excluded.created_at;
    """
    payload = {
        "run_id": run["run_id"],
        "model_stage": run["model_stage"],
        "model_name": run["model_name"],
        "outer_fold": run.get("outer_fold"),
        "status": run["status"],
        "config_hash": run["config_hash"],
        "seed": int(run["seed"]),
        "hardware_profile": run["hardware_profile"],
        "split_manifest_id": run["split_manifest_id"],
        "metric_contract_version": run["metric_contract_version"],
        "threshold": run.get("threshold"),
        "threshold_selection_method": run.get("threshold_selection_method"),
        "tuning_split": run.get("tuning_split"),
        "micro_precision": run.get("micro_precision"),
        "micro_recall": run.get("micro_recall"),
        "micro_f1": run.get("micro_f1"),
        "micro_iou": run.get("micro_iou"),
        "scene_macro_f1": run.get("scene_macro_f1"),
        "scene_macro_iou": run.get("scene_macro_iou"),
        "pr_auc": run.get("pr_auc"),
        "iou_tiny_1_2px": run.get("iou_tiny_1_2px"),
        "iou_small_3_10px": run.get("iou_small_3_10px"),
        "iou_large_gt_10px": run.get("iou_large_gt_10px"),
        "seamline_fp_rate": run.get("seamline_fp_rate"),
        "calfire_rule_mask_f1": run.get("calfire_rule_mask_f1"),
        "calfire_rule_mask_iou": run.get("calfire_rule_mask_iou"),
        "calfire_review_chip_agreement": run.get("calfire_review_chip_agreement"),
        "calfire_review_component_agreement": run.get("calfire_review_component_agreement"),
        "artifact_path": run.get("artifact_path"),
        "created_at": str(run.get("created_at") or utc_now_iso()),
    }
    with conn:
        conn.execute(sql, payload)


def insert_conformal_audit(conn: sqlite3.Connection, audit: dict[str, Any]) -> None:
    """Insert or update a `conformal_audit` record (enforces FK, empty_fraction==0, coverage_claim)."""
    sql = """
    INSERT INTO conformal_audit (
        audit_id, run_id, cal_mode, eval_unit, alpha, q_hat_0, q_hat_1,
        empirical_coverage, empirical_fire_coverage, empirical_nonfire_coverage,
        uncertain_fraction, empty_fraction, raw_empty_rate,
        seamline_uncertain_fraction, calfire_uncertain_fraction, coverage_claim, created_at
    ) VALUES (
        :audit_id, :run_id, :cal_mode, :eval_unit, :alpha, :q_hat_0, :q_hat_1,
        :empirical_coverage, :empirical_fire_coverage, :empirical_nonfire_coverage,
        :uncertain_fraction, :empty_fraction, :raw_empty_rate,
        :seamline_uncertain_fraction, :calfire_uncertain_fraction, :coverage_claim, :created_at
    )
    ON CONFLICT(audit_id) DO UPDATE SET
        run_id = excluded.run_id,
        cal_mode = excluded.cal_mode,
        eval_unit = excluded.eval_unit,
        alpha = excluded.alpha,
        q_hat_0 = excluded.q_hat_0,
        q_hat_1 = excluded.q_hat_1,
        empirical_coverage = excluded.empirical_coverage,
        empirical_fire_coverage = excluded.empirical_fire_coverage,
        empirical_nonfire_coverage = excluded.empirical_nonfire_coverage,
        uncertain_fraction = excluded.uncertain_fraction,
        empty_fraction = excluded.empty_fraction,
        raw_empty_rate = excluded.raw_empty_rate,
        seamline_uncertain_fraction = excluded.seamline_uncertain_fraction,
        calfire_uncertain_fraction = excluded.calfire_uncertain_fraction,
        coverage_claim = excluded.coverage_claim,
        created_at = excluded.created_at;
    """
    payload = dict(audit)
    payload.setdefault("created_at", utc_now_iso())
    with conn:
        conn.execute(sql, payload)


def audit_registry(
    conn: sqlite3.Connection,
    *,
    repo_root: Path = REPO_ROOT,
    require_empty_normalization_stats: bool = False,
) -> dict[str, Any]:
    """Verify SQLite registry constraints, zero NaN/Inf patches, zero running runs, and artifact links."""
    fk_on = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
    if fk_on != 1:
        raise RuntimeError("PRAGMA foreign_keys is not enabled on registry connection")

    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table';").fetchall()
    }
    missing_tables = [t for t in REQUIRED_TABLES if t not in tables]
    if missing_tables:
        raise RuntimeError(f"Missing required registry tables: {missing_tables}")

    nan_inf_count = int(
        conn.execute("SELECT COUNT(*) FROM patches WHERE has_nan != 0 OR has_inf != 0;").fetchone()[0]
    )
    if nan_inf_count != 0:
        raise RuntimeError(f"Registry patches contains {nan_inf_count} rows with has_nan or has_inf")

    bad_ext_split = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM patches
            WHERE dataset IN ('fusioka_seamlines', 'calfire')
              AND (cluster_id IS NOT NULL OR outer_fold IS NOT NULL);
            """
        ).fetchone()[0]
    )
    if bad_ext_split != 0:
        raise RuntimeError(
            f"External dataset contamination: {bad_ext_split} Seamlines/CalFire rows have cluster_id or outer_fold"
        )

    bad_fusioka_split = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM patches
            WHERE dataset = 'fusioka_s2'
              AND (cluster_id IS NULL OR outer_fold IS NULL);
            """
        ).fetchone()[0]
    )
    if bad_fusioka_split != 0:
        raise RuntimeError(
            f"Registry patches contains {bad_fusioka_split} fusioka_s2 rows missing cluster_id or outer_fold"
        )

    bad_fire_gt_valid = int(
        conn.execute("SELECT COUNT(*) FROM patches WHERE fire_pixels > valid_pixels;").fetchone()[0]
    )
    if bad_fire_gt_valid != 0:
        raise RuntimeError(
            f"Registry patches contains {bad_fire_gt_valid} rows with fire_pixels > valid_pixels"
        )

    running_count = int(
        conn.execute("SELECT COUNT(*) FROM experiment_runs WHERE status = 'running';").fetchone()[0]
    )
    if running_count != 0:
        raise RuntimeError(f"Registry experiment_runs contains {running_count} stale 'running' rows")

    norm_count = int(conn.execute("SELECT COUNT(*) FROM normalization_stats;").fetchone()[0])
    if require_empty_normalization_stats and norm_count != 0:
        raise RuntimeError(
            f"Expected empty normalization_stats in Phase 1, found {norm_count} rows"
        )

    bad_norm = int(
        conn.execute(
            "SELECT COUNT(*) FROM normalization_stats WHERE computed_from_split != 'outer_train' OR std < 1.0e-6;"
        ).fetchone()[0]
    )
    if bad_norm != 0:
        raise RuntimeError(f"Found {bad_norm} invalid normalization_stats rows")

    bad_conformal = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM conformal_audit
            WHERE empty_fraction != 0.0
               OR coverage_claim != 'empirical_only_spatial_dependence';
            """
        ).fetchone()[0]
    )
    if bad_conformal != 0:
        raise RuntimeError(f"Found {bad_conformal} invalid conformal_audit rows")

    completed_rows = conn.execute(
        """
        SELECT run_id, config_hash, hardware_profile, split_manifest_id, metric_contract_version,
               artifact_path, micro_f1, scene_macro_f1
        FROM experiment_runs
        WHERE status = 'completed';
        """
    ).fetchall()
    for row in completed_rows:
        for prov_col in ("config_hash", "hardware_profile", "split_manifest_id", "metric_contract_version"):
            if not str(row[prov_col] or "").strip():
                raise RuntimeError(f"Completed run {row['run_id']} missing provenance {prov_col}")
        art = row["artifact_path"]
        if not art:
            raise RuntimeError(f"Completed run {row['run_id']} missing artifact_path")
        if not resolve_repo_path(art, repo_root=repo_root).is_file():
            raise RuntimeError(f"Completed run {row['run_id']} points to missing artifact: {art}")
        if row["micro_f1"] is None or row["scene_macro_f1"] is None:
            raise RuntimeError(f"Completed run {row['run_id']} missing required F1 metrics")

    dataset_counts = {
        row["dataset"]: int(row["cnt"])
        for row in conn.execute(
            "SELECT dataset, COUNT(*) AS cnt FROM patches GROUP BY dataset;"
        ).fetchall()
    }
    run_status_counts = {
        row["status"]: int(row["cnt"])
        for row in conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM experiment_runs GROUP BY status;"
        ).fetchall()
    }

    return {
        "foreign_keys_enabled": True,
        "tables": sorted(REQUIRED_TABLES),
        "patch_counts_by_dataset": dataset_counts,
        "nan_inf_patch_rows": nan_inf_count,
        "normalization_stats_rows": norm_count,
        "running_experiment_runs": running_count,
        "experiment_run_status_counts": run_status_counts,
    }
