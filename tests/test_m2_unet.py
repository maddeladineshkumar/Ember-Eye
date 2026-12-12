"""Tests for Stage-1 M2 ResNet18-UNet, Focal-Tversky masking, OOF isolation, and end-to-end pipeline."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import torch
from PIL import Image

from src.data.registry import init_registry, replace_patches
from src.data.splits import build_fusioka_split_manifest, export_split_artifacts
from src.eval.metrics import StreamingThresholdSweep, select_threshold_oof
from src.models.m2_unet import (
    BCEDiceLoss,
    FocalTverskyLoss,
    compute_dl_spatial_from_ensemble_probs,
    compute_dl_spatial_from_logits,
    load_handoff_logit_archive,
    load_handoff_prob_archive,
    plan_d03_patch_samples,
    run_m2_pipeline,
    save_handoff_logit_archive,
    save_handoff_prob_archive,
)
from src.utils.config import load_config


def test_focal_tversky_and_bce_dice_mask_nodata_and_stay_finite_under_amp() -> None:
    crit_ft = FocalTverskyLoss()
    crit_bd = BCEDiceLoss()

    for crit in (crit_ft, crit_bd):
        z_valid = torch.tensor([[[[3.0, -3.0], [-2.0, 2.0]]]], dtype=torch.float32, requires_grad=True)
        y = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]], dtype=torch.float32)
        m_all = torch.ones((1, 1, 2, 2), dtype=torch.bool)
        loss_clean = crit(z_valid, y, m_all)

        # Inject extreme corrupted logits + labels on invalid pixels (valid_mask=False)
        z_bad = z_valid.detach().clone()
        z_bad[0, 0, 0, 1] = 40.0   # catastrophic FP if not masked
        z_bad[0, 0, 1, 0] = -40.0
        z_bad.requires_grad_(True)
        y_bad = y.clone()
        y_bad[0, 0, 0, 1] = 0.0
        y_bad[0, 0, 1, 0] = 1.0    # catastrophic FN if not masked
        m_sub = torch.tensor([[[[True, False], [False, True]]]], dtype=torch.bool)

        loss_masked = crit(z_bad, y_bad, m_sub)
        loss_masked.backward()
        assert torch.isfinite(loss_masked)
        assert z_bad.grad is not None and torch.isfinite(z_bad.grad).all()
        # Gradient on masked-out cells MUST be identically 0.0
        assert z_bad.grad[0, 0, 0, 1].item() == 0.0
        assert z_bad.grad[0, 0, 1, 0].item() == 0.0
        # Also test direct equality when valid mask is all True vs all-zero valid mask
        assert torch.isfinite(crit(z_valid, y, torch.zeros_like(m_all)))

        # Masked-out NaN/Inf logits must NOT poison finite loss or valid gradients
        z_nan = z_valid.detach().clone()
        z_nan[0, 0, 0, 1] = float("nan")
        z_nan.requires_grad_(True)
        loss_nan = crit(z_nan, y, m_sub)
        loss_nan.backward()
        assert torch.isfinite(loss_nan)
        assert torch.isfinite(z_nan.grad[0, 0, 0, 0])
        assert z_nan.grad[0, 0, 0, 1].item() == 0.0

    # Float16 AMP forward/backward stress check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for logits_val, target_val in ((30.0, 1.0), (-30.0, 0.0), (0.0, 0.0)):
        z = torch.full((2, 1, 16, 16), logits_val, dtype=torch.float16, device=device, requires_grad=True)
        y = torch.full((2, 1, 16, 16), target_val, dtype=torch.float32, device=device)
        v = torch.ones((2, 1, 16, 16), dtype=torch.bool, device=device)
        v[:, :, :2, :2] = False
        loss = crit_ft(z, y, v)
        loss.backward()
        assert torch.isfinite(loss)
        assert z.grad is not None and torch.isfinite(z.grad).all()


def test_dl_spatial_features_reflect_padding_and_finiteness() -> None:
    logits = np.full((16, 16), -40.0, dtype=np.float32)
    logits[0, 0] = 40.0
    logits[8, 8] = 0.0
    valid = np.ones((16, 16), dtype=bool)
    valid[0, 0] = False  # Invalid pixel must be masked out before 3x3 mean / 9x9 max

    feats = compute_dl_spatial_from_logits(logits, valid)
    assert set(feats.keys()) == {"p_dl", "dl_logit", "h_dl_entropy", "p_dl_3x3_mean", "p_dl_9x9_max"}
    for k, arr in feats.items():
        assert arr.shape == (16, 16)
        assert np.isfinite(arr).all(), f"Non-finite in {k}"
    # Because (0,0) is invalid, (0,1) should NOT see p=1.0 from (0,0) in 3x3 mean or 9x9 max
    assert feats["p_dl_3x3_mean"][0, 1] < 0.01
    assert feats["p_dl_9x9_max"][0, 1] == pytest.approx(0.0, abs=1e-6)
    # Center spike (8,8) has p=0.5, so 9x9 max around (8,8) is 0.5 and 3x3 mean is ~0.5/9
    assert feats["p_dl"][8, 8] == pytest.approx(0.5, abs=1e-6)
    assert feats["p_dl_9x9_max"][12, 12] == pytest.approx(0.5, abs=1e-6)
    assert feats["p_dl_3x3_mean"][8, 8] == pytest.approx(0.5 / 9.0, abs=1e-5)

    # Ensemble probs boundary 0.0 and 1.0 must produce finite logits & entropies
    ens_p = np.zeros((16, 16), dtype=np.float32)
    ens_p[0, 0] = 1.0
    ens_feats = compute_dl_spatial_from_ensemble_probs(ens_p, np.ones((16, 16), dtype=bool))
    for arr in ens_feats.values():
        assert np.isfinite(arr).all()


def test_streaming_threshold_sweep_matches_select_threshold_oof_exactly() -> None:
    rng = np.random.default_rng(99)
    tile_ids = ["T1", "T1", "T2", "T3_ZERO"]
    gt_masks = []
    prob_maps = []
    valid_masks = []
    sweeper = StreamingThresholdSweep(grid_min=0.05, grid_max=0.95, grid_steps=181)

    for tid in tile_ids:
        gt = np.zeros((16, 16), dtype=np.uint8)
        if tid != "T3_ZERO":
            gt[rng.integers(0, 16, size=5), rng.integers(0, 16, size=5)] = 1
        prob = rng.uniform(0.0, 1.0, size=(16, 16)).astype(np.float32)
        # Inject exact grid boundary probability values
        prob[0, 0] = np.float32(0.50)
        prob[0, 1] = np.float32(0.05)
        prob[0, 2] = np.float32(0.95)
        valid = np.ones((16, 16), dtype=bool)
        valid[15, 15] = False
        gt_masks.append(gt)
        prob_maps.append(prob)
        valid_masks.append(valid)
        sweeper.add_patch(tid, gt, prob, valid)

    tau_ref, score_ref = select_threshold_oof(tile_ids, gt_masks, prob_maps, valid_masks)
    tau_stream, score_stream = sweeper.finalize()
    assert tau_stream == pytest.approx(tau_ref, abs=1e-12)
    assert score_stream == pytest.approx(score_ref, abs=1e-12)

    # Exact float32 grid boundary check (float32(0.95) >= 0.95 under NEP 50 must match!)
    gt_b = np.zeros((4, 4), dtype=np.uint8)
    gt_b[0, 0] = 1
    p_b = np.full((4, 4), 0.94, dtype=np.float32)
    p_b[0, 0] = np.float32(0.95)
    v_b = np.ones((4, 4), dtype=bool)
    tau_b_ref, score_b_ref = select_threshold_oof(["T1"], [gt_b], [p_b], [v_b])
    sw_b = StreamingThresholdSweep(grid_min=0.05, grid_max=0.95, grid_steps=181)
    sw_b.add_patch("T1", gt_b, p_b, v_b)
    tau_b_sw, score_b_sw = sw_b.finalize()
    assert tau_b_sw == pytest.approx(tau_b_ref, abs=1e-12)
    assert score_b_sw == pytest.approx(score_b_ref, abs=1e-12)


def test_plan_d03_patch_samples_large_corpus_ratios() -> None:
    recs = [
        {
            "patch_id": f"p{i:04d}",
            "valid_pixels": 1000,
            "fire_pixels": 5 if i < 20 else 0,
            "hard_clutter_pixels": 200 if i >= 20 else 0,
            "ordinary_bg_pixels": 795 if i < 20 else 800,
        }
        for i in range(100)
    ]
    plan = plan_d03_patch_samples(recs, seed=42, outer_fold=2, background_ratio_per_pos=20)
    assert plan["sampling_seed"] == 44
    assert plan["n_pos"] == 100
    assert plan["n_hard_clutter"] == 1000
    assert plan["n_ordinary_bg"] == 1000
    assert sum(len(v) for v in plan["hard_offsets_by_patch"].values()) == 1000
    assert sum(len(v) for v in plan["ord_offsets_by_patch"].values()) == 1000


def _setup_synthetic_m2_corpus(tmp_path: Path) -> tuple[dict[str, Any], Path, dict[str, Any], list[dict[str, Any]]]:
    cfg = load_config("configs/m2_unet.yaml")
    tiles = [
        "T12TUQ", "T16SCD", "T19FDA", "T20JQR", "T21LVK", "T21WXU",
        "T22MEA", "T30PYB", "T30SUG", "T30UYC", "T35ULR", "T36LWL",
        "T37MCM", "T37TEN", "T38SPA", "T39TWN", "T39UXT", "T43TGH",
        "T43VED", "T47RPJ", "T49WFM", "T50TLK", "T52LFL", "T52VFQ",
        "T52WES", "T55HGV",
    ]
    zero_fire = {"T19FDA", "T43TGH", "T21WXU", "T30PYB"}

    # 2 patches per tile = 52 patches (64x64)
    tile_stats = []
    for idx, t in enumerate(tiles):
        is_zf = t in zero_fire
        tile_stats.append(
            {
                "tile_id": t,
                "fire_pixels": 0 if is_zf else (idx + 1) * 4,
                "fire_patches": 0 if is_zf else 1,
                "total_patches": 2,
                "valid_patches": 2,
                "jointly_valid_patches": 2,
                "valid_pixels": 2 * 64 * 64,
            }
        )

    manifest = build_fusioka_split_manifest(tile_stats, cfg)
    tables_dir = tmp_path / "outputs" / "tables"
    export_split_artifacts(manifest, {"passed": True}, tables_dir)

    fusioka_dir = tmp_path / "data" / "raw" / "fusioka_s2"
    imgs_dir = fusioka_dir / "gdal_croped_full" / "imgs_256_with_nodata"
    anns_dir = fusioka_dir / "gdal_croped_full" / "annotations"
    imgs_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    patch_rows = []
    for idx, t in enumerate(tiles):
        for p_num in (1, 2):
            arr = rng.integers(800, 1500, size=(64, 64, 6), dtype=np.uint16)
            ann = np.zeros((64, 64), dtype=np.uint8)
            if p_num == 1 and t not in zero_fire:
                arr[10:12, 10:12, 5] = 22000  # intense SWIR2 fire
                ann[10:12, 10:12] = 1
            else:
                # Hard SWIR clutter pixels in background patches
                arr[20:24, 20:24, 5] = 3200
                arr[20:24, 20:24, 3] = 2500
            stem = f"{t}_20200801T000000_20m_stack_p0000{p_num}"
            tifffile.imwrite(imgs_dir / f"{stem}.tif", arr)
            tifffile.imwrite(anns_dir / f"{t}_20200801T000000_20m_stack_maskf_p0000{p_num}.tif", ann)
            patch_rows.append(
                {
                    "patch_id": stem,
                    "dataset": "fusioka_s2",
                    "tile_id": t,
                    "cluster_id": manifest["tile_to_cluster"][t],
                    "outer_fold": manifest["tile_to_fold"][t],
                    "fire_pixels": int(ann.sum()),
                    "valid_pixels": 64 * 64,
                    "sat_pixels": 0,
                    "has_nan": 0,
                    "has_inf": 0,
                }
            )

    # Synthetic Seamlines (2 patches) & CalFire test (1 chip)
    seam_dir = tmp_path / "data" / "raw" / "fusioka_seamlines"
    (seam_dir / "gdal_patches_441").mkdir(parents=True)
    for k in range(2):
        tifffile.imwrite(
            seam_dir / "gdal_patches_441" / f"T01UGT_20200801T000000_b12b11b8a_p0000{k}.tif",
            rng.integers(900, 1400, size=(64, 64, 3), dtype=np.uint16),
        )

    cf_dir = tmp_path / "data" / "raw" / "calfire_s2_25fires"
    (cf_dir / "images").mkdir(parents=True)
    (cf_dir / "masks").mkdir(parents=True)
    pd.DataFrame([{"fire": "Slater", "split": "test", "chips": 1, "fire_chips": 1, "fire_px": 2}]).to_csv(
        cf_dir / "partitions.csv", index=False
    )
    pd.DataFrame(
        [{"file_name": "slater_0.png", "fire": "Slater", "date": "2020-09-09", "day_of_burn": 1, "fire_px": 2, "nodata_pct": 0.0}]
    ).to_csv(cf_dir / "summary.csv", index=False)
    Image.fromarray(rng.integers(20, 120, size=(64, 64, 3), dtype=np.uint8)).save(cf_dir / "images" / "slater_0.png")
    cf_m = np.zeros((64, 64), dtype=np.uint8)
    cf_m[0, :2] = 1
    cf_m[5, 5] = 255
    Image.fromarray(cf_m).save(cf_dir / "masks" / "slater_0.png")

    db_path = tmp_path / "data" / "active_fire_registry.db"
    conn = init_registry(db_path)
    replace_patches(conn, patch_rows)
    conn.close()

    cfg_tmp = json.loads(json.dumps(cfg))
    cfg_tmp["paths"]["fusioka_s2_dir"] = str(fusioka_dir)
    cfg_tmp["paths"]["seamlines_dir"] = str(seam_dir)
    cfg_tmp["paths"]["calfire_dir"] = str(cf_dir)
    cfg_tmp["paths"]["registry_db"] = str(db_path)
    cfg_tmp["paths"]["features_dir"] = str(tmp_path / "data" / "features")
    cfg_tmp["paths"]["outputs_dir"] = str(tmp_path / "outputs")
    cfg_tmp["paths"]["checkpoints_dir"] = str(tmp_path / "outputs" / "checkpoints")
    cfg_tmp["paths"]["predictions_dir"] = str(tmp_path / "outputs" / "predictions")
    cfg_tmp["paths"]["tables_dir"] = str(tables_dir)
    cfg_tmp["paths"]["figures_dir"] = str(tmp_path / "outputs" / "figures")
    cfg_tmp["paths"]["logs_dir"] = str(tmp_path / "outputs" / "logs")
    cfg_tmp["datasets"]["fusioka_s2"]["expected_patches"] = 52
    cfg_tmp["datasets"]["fusioka_s2"]["expected_jointly_valid_patches"] = 52
    cfg_tmp["datasets"]["fusioka_s2"]["expected_mask1_fire_pixels"] = sum(r["fire_pixels"] for r in patch_rows)
    cfg_tmp["datasets"]["fusioka_seamlines"]["expected_patches"] = 2
    return cfg_tmp, db_path, manifest, patch_rows


def test_m2_pipeline_end_to_end_synthetic_and_resume(tmp_path: Path) -> None:
    """Run full Phase 2 M2 pipeline on a synthetic 24-cluster mini-corpus (0 leakage, D-03, cleanup)."""
    cfg_tmp, db_path, manifest, patch_rows = _setup_synthetic_m2_corpus(tmp_path)
    tables_dir = Path(cfg_tmp["paths"]["tables_dir"])

    res = run_m2_pipeline(
        cfg_tmp,
        repo_root=tmp_path,
        folds=[0, 1],
        resume=False,
        epochs_override=1,
        batch_size_override=8,
        num_workers_override=0,
        cooldown_inner_sec=0.0,
        cooldown_outer_sec=0.0,
        keep_checkpoints=False,
        export_handoff=True,
        export_external_handoff=True,
        encoder_weights=None,
    )

    assert Path(res["fold_metrics_csv"]).is_file()
    assert Path(res["summary_csv"]).is_file()
    assert Path(res["provenance_json"]).is_file()
    assert res["outputs_total_mb"] < 200.0
    # Temporary .pth weights must be cleaned up
    assert list((tmp_path / "outputs" / "checkpoints").glob("*.pth*")) == []

    # Verify OOF provenance & zero inner-fold leakage on fold 0
    oof_f0 = pd.read_parquet(tmp_path / "outputs" / "predictions" / "m2_oof_dl_spatial_fold0.parquet")
    inner_map_0 = manifest["inner_4fold_splits"]["0"]
    assert set(oof_f0["outer_fold"].unique()) <= {1, 2, 3, 4} or (oof_f0["outer_fold"] == 0).all()
    # outer_fold column records target outer fold 0; check cluster_id NEVER intersects outer_test fold 0
    f0_test_clusters = {c for c, f in manifest["cluster_to_fold"].items() if int(f) == 0}
    assert set(oof_f0["cluster_id"]).isdisjoint(f0_test_clusters)
    for cid, in_f in oof_f0[["cluster_id", "inner_fold"]].drop_duplicates().itertuples(index=False):
        assert int(in_f) == int(inner_map_0[cid])
    assert int((oof_f0["stratum"] == "fire_pos").sum()) == sum(
        r["fire_pixels"] for r in patch_rows if r["outer_fold"] != 0
    )

    # Verify handoff logit & prob archives exist, stay finite, and preserve dl_spatial features
    ot_pq = tmp_path / "data" / "features" / "m2_handoff" / "outer_test_fold0_zdl_f16.parquet"
    ot_idx = tmp_path / "data" / "features" / "m2_handoff" / "outer_test_fold0_zdl_index.json"
    ot_z_map = load_handoff_logit_archive(ot_pq, ot_idx)
    ot_map = load_handoff_prob_archive(ot_pq, ot_idx)
    assert len(ot_map) == len(ot_z_map) == sum(1 for r in patch_rows if r["outer_fold"] == 0)
    for pid, arr in ot_map.items():
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()
        assert (arr >= 0.0).all() and (arr <= 1.0).all()
        dl_feats = compute_dl_spatial_from_logits(ot_z_map[pid], np.ones_like(arr, dtype=bool))
        assert all(np.isfinite(v).all() for v in dl_feats.values())

    # Verify SQLite normalization_stats (15 rows) and experiment_runs (0 running)
    with sqlite3.connect(db_path) as c2:
        assert int(c2.execute("SELECT COUNT(*) FROM normalization_stats;").fetchone()[0]) == 15
        assert int(c2.execute("SELECT COUNT(*) FROM experiment_runs WHERE status = 'running';").fetchone()[0]) == 0
        assert int(c2.execute("SELECT COUNT(*) FROM experiment_runs WHERE model_stage = 'M2' AND status = 'completed';").fetchone()[0]) == 2

    # Verify interruption flips 'running' -> 'failed' (0 stale running) and --resume finishes fold 2
    import src.models.m2_unet as m2_mod

    orig_train = m2_mod.train_single_inner_model
    calls = {"n": 0}

    def _boom_on_second_inner(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("Simulated Ctrl+C")
        return orig_train(*args, **kwargs)

    m2_mod.train_single_inner_model = _boom_on_second_inner
    try:
        with pytest.raises(KeyboardInterrupt):
            run_m2_pipeline(
                cfg_tmp,
                repo_root=tmp_path,
                folds=[2],
                resume=True,
                epochs_override=1,
                batch_size_override=8,
                num_workers_override=0,
                cooldown_inner_sec=0.0,
                cooldown_outer_sec=0.0,
                encoder_weights=None,
            )
    finally:
        m2_mod.train_single_inner_model = orig_train

    with sqlite3.connect(db_path) as c3:
        assert int(c3.execute("SELECT COUNT(*) FROM experiment_runs WHERE status = 'running';").fetchone()[0]) == 0
        assert int(c3.execute("SELECT COUNT(*) FROM experiment_runs WHERE outer_fold = 2 AND status = 'failed';").fetchone()[0]) == 1

    # Resume fold 2 cleanly (inner 0 reused from checkpoint, inner 1..3 trained)
    res_resume = run_m2_pipeline(
        cfg_tmp,
        repo_root=tmp_path,
        folds=[2],
        resume=True,
        epochs_override=1,
        batch_size_override=8,
        num_workers_override=0,
        cooldown_inner_sec=0.0,
        cooldown_outer_sec=0.0,
        encoder_weights=None,
    )
    assert res_resume["summary"]["n_folds"] == 3
    with sqlite3.connect(db_path) as c4:
        assert int(c4.execute("SELECT COUNT(*) FROM experiment_runs WHERE status = 'running';").fetchone()[0]) == 0
        assert int(c4.execute("SELECT COUNT(*) FROM experiment_runs WHERE model_stage = 'M2' AND status = 'completed';").fetchone()[0]) == 3


def test_handoff_logit_and_prob_archive_precision_and_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    # Cover deep negative background logits (-25..-14), threshold band (-4..+4), and megafire (+20)
    z1 = rng.uniform(-25.0, 20.0, size=(16, 16)).astype(np.float32)
    z1[0, :5] = np.array([-30.0, -16.28, -3.5, 0.0, 10.0], dtype=np.float32)
    z2 = rng.uniform(-22.0, -13.0, size=(16, 16)).astype(np.float32)

    pq_z = tmp_path / "test_zdl.parquet"
    idx_z = tmp_path / "test_zdl_idx.json"
    nbytes = save_handoff_logit_archive(pq_z, idx_z, ["patch_a", "patch_b"], [z1, z2])
    assert nbytes > 0

    loaded_z = load_handoff_logit_archive(pq_z, idx_z)
    assert list(loaded_z.keys()) == ["patch_a", "patch_b"]
    # Exact float16 preservation for |z| <= 6.0 (covers p in [0.0025, 0.9975])
    in_core = np.abs(z1) <= 6.0
    np.testing.assert_array_equal(loaded_z["patch_a"][in_core], z1[in_core].astype(np.float16).astype(np.float32))
    # Bounded unbiased <= 0.0625 logit error in extreme tail |z| > 6.0 (NO zeroing out!)
    in_tail = np.abs(z1) > 6.0
    assert np.max(np.abs(loaded_z["patch_a"][in_tail] - z1[in_tail])) <= 0.07
    assert np.max(np.abs(loaded_z["patch_b"] - z2)) <= 0.07

    # Verify prob roundtrip stays strictly non-zero and accurate across [1e-12, 1.0 - 1e-12]
    loaded_p = load_handoff_prob_archive(pq_z, idx_z)
    assert (loaded_p["patch_b"] > 0.0).all()

    p1 = rng.uniform(0.0, 1.0, size=(16, 16)).astype(np.float32)
    p2 = rng.uniform(1e-10, 1e-6, size=(16, 16)).astype(np.float32)
    pq_p = tmp_path / "test_pdl.parquet"
    idx_p = tmp_path / "test_pdl_idx.json"
    save_handoff_prob_archive(pq_p, idx_p, ["pa", "pb"], [p1, p2])
    lp = load_handoff_prob_archive(pq_p, idx_p)
    assert np.max(np.abs(lp["pa"] - p1)) <= 0.0005
    assert (lp["pb"] > 0.0).all()
    assert np.max(np.abs(lp["pb"] - p2) / p2) <= 0.07


def test_audit_saved_m2_oof_threshold_sensitivity_and_leakage_guard(tmp_path: Path) -> None:
    import json
    import pandas as pd
    from src.eval.phase_bc_experiments import (
        audit_saved_m2_oof_threshold_sensitivity,
        build_wide_threshold_grid,
    )

    grid = build_wide_threshold_grid()
    assert abs(grid[0] - 0.05) < 1e-9
    assert abs(grid[180] - 0.95) < 1e-9
    assert abs(grid[-1] - 0.9999) < 1e-9
    assert np.all(np.diff(grid) > 0)

    tables_dir = tmp_path / "outputs/tables"
    pred_dir = tmp_path / "outputs/predictions"
    feat_dir = tmp_path / "data/features"
    tables_dir.mkdir(parents=True)
    pred_dir.mkdir(parents=True)
    feat_dir.mkdir(parents=True)

    # 5 tiles across folds 0 and 1, with 4 inner clusters inside fold 0 outer_train
    patch_rows = [
        {"patch_id": "p0", "tile_id": "T0", "cluster_id": "C0", "outer_fold": 0, "valid_pixels": 1000, "fire_pixels": 5, "sat_pixels": 0, "hard_clutter_pixels": 20, "ordinary_bg_pixels": 975},
        {"patch_id": "p1", "tile_id": "T1", "cluster_id": "C1", "outer_fold": 1, "valid_pixels": 1000, "fire_pixels": 4, "sat_pixels": 0, "hard_clutter_pixels": 40, "ordinary_bg_pixels": 956},
        {"patch_id": "p2", "tile_id": "T2", "cluster_id": "C2", "outer_fold": 2, "valid_pixels": 1000, "fire_pixels": 2, "sat_pixels": 0, "hard_clutter_pixels": 40, "ordinary_bg_pixels": 958},
        {"patch_id": "p3", "tile_id": "T3", "cluster_id": "C3", "outer_fold": 3, "valid_pixels": 1000, "fire_pixels": 0, "sat_pixels": 0, "hard_clutter_pixels": 40, "ordinary_bg_pixels": 960},
        {"patch_id": "p4", "tile_id": "T4", "cluster_id": "C4", "outer_fold": 4, "valid_pixels": 1000, "fire_pixels": 0, "sat_pixels": 0, "hard_clutter_pixels": 40, "ordinary_bg_pixels": 960},
    ]
    pd.DataFrame(patch_rows).to_csv(feat_dir / "fusioka_patch_index.csv", index=False)

    logits = np.array([3.5, 3.2, 2.0, -4.0, -5.0, -6.0, 3.0, 2.8, -4.5, -5.5, 1.5, 1.2, -3.5, -4.5, -5.0, -6.0, -5.5, -6.5], dtype=np.float32)
    probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    oof_df = pd.DataFrame({
        "patch_id": ["p1"]*6 + ["p2"]*4 + ["p3"]*4 + ["p4"]*4,
        "tile_id": ["T1"]*6 + ["T2"]*4 + ["T3"]*4 + ["T4"]*4,
        "cluster_id": ["C1"]*6 + ["C2"]*4 + ["C3"]*4 + ["C4"]*4,
        "outer_fold": np.zeros(18, dtype=np.int8),
        "inner_fold": np.array([0]*6 + [1]*4 + [2]*4 + [3]*4, dtype=np.int8),
        "source_model_id": ["resnet18_unet_3band_fold0_inner0"]*6 + ["resnet18_unet_3band_fold0_inner1"]*4 + ["resnet18_unet_3band_fold0_inner2"]*4 + ["resnet18_unet_3band_fold0_inner3"]*4,
        "row": np.arange(18, dtype=np.int16),
        "col": np.arange(18, dtype=np.int16),
        "label": np.array([1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.uint8),
        "stratum": [
            "fire_pos", "fire_pos", "fire_pos", "hard_swir_clutter", "hard_swir_clutter", "ordinary_background",
            "fire_pos", "fire_pos", "hard_swir_clutter", "ordinary_background",
            "fire_pos", "fire_pos", "hard_swir_clutter", "ordinary_background",
            "hard_swir_clutter", "hard_swir_clutter", "ordinary_background", "ordinary_background",
        ],
        "p_dl": probs,
        "dl_logit": logits,
        "h_dl_entropy": np.full(18, 0.1, dtype=np.float32),
        "p_dl_3x3_mean": probs,
        "p_dl_9x9_max": probs,
    })
    pq_path = pred_dir / "m2_oof_dl_spatial_fold0.parquet"
    oof_df.to_parquet(pq_path, index=False)

    (tables_dir / "split_audit_fusioka_24c_5f_seed42_v1.json").write_text(json.dumps({
        "passed": True,
        "outer_train_test_tile_overlap_count": 0,
        "outer_train_test_cluster_overlap_count": 0,
        "locked_pairs_intact": True,
        "split_manifest_id": "test_split_v1",
    }), encoding="utf-8")
    (tables_dir / "m2_oof_provenance.json").write_text(json.dumps({
        "config_hash": "testhash",
        "folds": {
            "0": {
                "zero_in_sample_predictions": True,
                "zero_outer_test_in_oof": True,
                "inner_models": {str(i): {"best_epoch": 10 + i, "best_val_f1_05": 0.8} for i in range(4)},
                "oof_export": {
                    "oof_parquet_path": str(pq_path),
                    "n_pos": 7,
                    "n_hard_clutter": 6,
                    "n_ordinary_bg": 5,
                    "n_total_sampled_rows": 18,
                    "tau_star": 0.95,
                    "oof_scene_macro_f1": 0.85,
                    "inner_oof_counts": {
                        "0": {"oof_sampled_rows": 6},
                        "1": {"oof_sampled_rows": 4},
                        "2": {"oof_sampled_rows": 4},
                        "3": {"oof_sampled_rows": 4},
                    },
                },
            }
        },
    }), encoding="utf-8")
    pd.DataFrame([{"outer_fold": 0, "threshold": 0.95, "oof_scene_macro_f1": 0.85}]).to_csv(
        tables_dir / "m2_fold_metrics.csv", index=False
    )

    rep = audit_saved_m2_oof_threshold_sensitivity(repo_root=tmp_path)
    assert rep["ceiling_folds_at_0_95"] == [0]
    assert (tables_dir / "experiments/phase_b1_m2_threshold_curves.csv").exists()
    assert (tables_dir / "experiments/phase_b1_m2_threshold_summary.csv").exists()
    assert (tables_dir / "phase_bc_experiment_log.json").exists()

    # Leak an outer_test tile into OOF and verify leakage guard fails loudly
    leaked_df = oof_df.copy()
    leaked_df.loc[0, "tile_id"] = "T0"
    leaked_df.to_parquet(pq_path, index=False)
    with pytest.raises(AssertionError, match="leaked outer_test tiles"):
        audit_saved_m2_oof_threshold_sensitivity(repo_root=tmp_path)


def test_m2_streaming_experiment_parity_and_isolation(tmp_path: Path) -> None:
    import sqlite3
    import pandas as pd
    from src.data.registry import audit_registry, connect_registry
    from src.eval.phase_bc_experiments import run_m2_streaming_experiment

    cfg_tmp, prod_db, _, _ = _setup_synthetic_m2_corpus(tmp_path)

    # 1. Run isolated `run_m2_pipeline` on fold 0 (`val_f1_05`, rich metrics, no OOF parquet)
    res_pipe = run_m2_pipeline(
        cfg_tmp,
        repo_root=tmp_path,
        folds=[0],
        resume=False,
        epochs_override=2,
        batch_size_override=8,
        num_workers_override=0,
        cooldown_inner_sec=0.0,
        cooldown_outer_sec=0.0,
        keep_checkpoints=False,
        export_handoff=False,
        export_external_handoff=False,
        encoder_weights=None,
        val_every_n_epochs=1,
        experiment_tag="exp_ref",
        save_oof_parquet=False,
        rich_val_metrics=True,
        checkpoint_metric="val_f1_05",
    )
    # Production DB must remain untouched by experimental runs
    with sqlite3.connect(prod_db) as c_prod:
        assert int(c_prod.execute("SELECT COUNT(*) FROM experiment_runs;").fetchone()[0]) == 0
    exp_db = prod_db.parent / "phase_bc_experiments_registry.db"
    assert exp_db.is_file()
    assert not list((tmp_path / "outputs/predictions/experiments").glob("*.parquet"))

    # 2. Run streaming multi-objective experiment (val_f1_05 + val_ap + val_scene_macro_f1_best) on fold 0
    rep = run_m2_streaming_experiment(
        experiment_id="TEST_B2_STREAM",
        phase="B2",
        decision_ref="D-10",
        hypothesis="parity check",
        artifact_prefix="test_b2",
        objective_metrics=("val_f1_05", "val_ap", "val_scene_macro_f1_best"),
        cfg=cfg_tmp,
        repo_root=tmp_path,
        folds=[0],
        resume=False,
        epochs_override=2,
        batch_size_override=8,
        num_workers_override=0,
        cooldown_inner_sec=0.0,
        cooldown_outer_sec=0.0,
        encoder_weights=None,
        val_every_n_epochs=1,
    )
    assert rep["status"] == "completed"
    assert len(list((tmp_path / "outputs/checkpoints").glob("*.pth*"))) == 0

    pipe_row = pd.read_csv(res_pipe["fold_metrics_csv"]).iloc[0]
    stream_df = pd.read_csv(tmp_path / "outputs/tables/experiments/test_b2_fold_metrics.csv")
    stream_f1_row = stream_df[stream_df["candidate"] == "val_f1_05"].iloc[0]

    # Exact parity between incremental 4-inner streaming evaluation and full `run_m2_pipeline`
    assert float(stream_f1_row["threshold"]) == pytest.approx(float(pipe_row["threshold"]), abs=1e-6)
    assert float(stream_f1_row["oof_scene_macro_f1"]) == pytest.approx(float(pipe_row["oof_scene_macro_f1"]), abs=1e-6)
    assert float(stream_f1_row["micro_f1"]) == pytest.approx(float(pipe_row["micro_f1"]), abs=1e-5)
    assert float(stream_f1_row["scene_macro_f1"]) == pytest.approx(float(pipe_row["scene_macro_f1"]), abs=1e-5)
    assert float(stream_f1_row["pr_auc"]) == pytest.approx(float(pipe_row["pr_auc"]), abs=1e-5)

    curves_df = pd.read_csv(tmp_path / "outputs/tables/experiments/test_b2_oof_curves.csv")
    assert curves_df["threshold"].nunique() == 232
    epoch_df = pd.read_csv(tmp_path / "outputs/tables/experiments/test_b2_epoch_curves.csv")
    assert len(epoch_df) == 8  # 4 inner folds x 2 epochs

    with connect_registry(exp_db) as c_exp:
        aud = audit_registry(c_exp, repo_root=tmp_path, require_empty_normalization_stats=False)
        assert aud["running_experiment_runs"] == 0
        assert aud["experiment_run_status_counts"]["completed"] == 4  # 1 from exp_ref + 3 from TEST_B2_STREAM
