"""Phase 0 environment, dependency compatibility, config, and hardware preflight tests."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

from src.utils.config import REPO_ROOT, _deep_merge, compute_config_hash, load_config, resolve_repo_path
from src.utils.preflight import run_preflight, select_hardware_profile


def test_python_version_and_required_imports() -> None:
    """Verify Python 3.10–3.12 (< 3.13; 3.10/3.11 recommended) and clean import of all required packages."""
    assert (3, 10) <= sys.version_info[:2] < (3, 13)
    report = run_preflight()
    assert "hardware" in report
    assert "packages" in report
    expected_packages = {
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "pyyaml",
        "tqdm",
        "psutil",
        "requests",
        "sqlite3 (stdlib)",
        "torch",
        "torchvision",
        "timm",
        "segmentation-models-pytorch",
        "einops",
        "huggingface_hub",
        "lightgbm",
        "xgboost",
        "scikit-learn",
        "shap",
        "matplotlib",
        "pytest",
    }
    assert expected_packages.issubset(report["packages"].keys())


def test_no_heavy_gis_packages_installed() -> None:
    """Verify heavy compiled GIS stacks (GDAL/rasterio/ee) are omitted per spec."""
    for forbidden in ("osgeo", "gdal", "rasterio", "ee"):
        with pytest.raises(ModuleNotFoundError):
            __import__(forbidden)


def test_configs_and_directory_contract() -> None:
    """Verify YAML configs, band/mosaic invariants, anti-leakage settings, and .gitignore."""
    base = load_config()
    assert base["project"]["seed"] == 42
    assert base["bands"]["eps"] == pytest.approx(1e-8)
    assert base["bands"]["reflectance_floor"] == pytest.approx(0.0)
    assert base["bands"]["bais2_clip_min"] == pytest.approx(-10.0)
    assert base["bands"]["bais2_clip_max"] == pytest.approx(10.0)
    assert base["bands"]["index_by_esa_name"]["B8A"] == 8
    assert base["bands"]["index_by_esa_name"]["B9"] == 9
    assert base["bands"]["galileo_10band_indices"] == [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]
    assert len(base["bands"]["galileo_10band_indices"]) == len(base["bands"]["galileo_10band_names"]) == 10
    assert base["runtime"]["max_active_outputs_mb"] == pytest.approx(200.0)
    assert base["runtime"]["mosaic_storage_dtype"] == "float16"

    splits = base["splits"]
    assert splits["train"]["scene_counts"]["scene1"] == 864
    assert splits["train"]["scene_counts"]["scene2"] == 594
    assert splits["train"]["expected_patches"] == 1458
    assert splits["val"]["expected_patches"] == 504
    assert splits["test"]["expected_patches"] == 504
    assert splits["total_patches"] == 2466

    geom = base["mosaic_geometry"]
    s3 = geom["scene_grids"]["scene3"]
    assert (s3["rows"] - 1) * geom["stride"] + geom["patch_height"] == s3["canvas_height"] == 5504
    assert (s3["cols"] - 1) * geom["stride"] + geom["patch_width"] == s3["canvas_width"] == 13952
    s4 = geom["scene_grids"]["scene4"]
    assert (s4["rows"] - 1) * geom["stride"] + geom["patch_height"] == s4["canvas_height"] == 8192
    assert (s4["cols"] - 1) * geom["stride"] + geom["patch_width"] == s4["canvas_width"] == 9344

    for stage_cfg in (
        "configs/m0_baseline.yaml",
        "configs/b_dafdm.yaml",
        "configs/m1_tabular.yaml",
        "configs/m2_unet.yaml",
        "configs/m3_galileo.yaml",
        "configs/m4_hybrid.yaml",
        "configs/m5_uq_xai.yaml",
    ):
        merged = load_config(stage_cfg)
        assert len(compute_config_hash(merged)) == 16

    bdafdm_cfg = load_config("configs/b_dafdm.yaml")
    assert bdafdm_cfg["default_variant"] == "canonical_3band_plus_s5p"
    assert bdafdm_cfg["primary_variants"] == ["canonical_3band", "canonical_3band_plus_s5p"]
    assert "include_s5p_aerosol" not in bdafdm_cfg["inputs"]
    assert "canonical_3band" in bdafdm_cfg["variants"]
    assert "canonical_3band_plus_s5p" in bdafdm_cfg["variants"]
    assert bdafdm_cfg["variants"]["canonical_3band"]["optical_bands"] == ["B12", "B11", "B2"]
    assert bdafdm_cfg["variants"]["canonical_3band"]["include_s5p_aerosol"] is False
    assert bdafdm_cfg["variants"]["canonical_3band_plus_s5p"]["include_s5p_aerosol"] is True
    assert bdafdm_cfg["architecture"]["encoder_stages"] == 5
    assert bdafdm_cfg["architecture"]["encoder_resolutions"] == ["1", "1/2", "1/4", "1/8", "1/16"]
    assert bdafdm_cfg["architecture"]["decoder_module"] == "custom_efpm_eca"
    assert bdafdm_cfg["inference"]["fixed_threshold"] == pytest.approx(0.50)
    assert bdafdm_cfg["inference"]["also_log_train_oof_threshold_sensitivity"] is False

    m1_cfg = load_config("configs/m1_tabular.yaml")
    assert m1_cfg["grid"]["mode"] == "cell_160m"
    assert m1_cfg["grid"]["cell_size_px"] == 16
    assert m1_cfg["grid"]["upsampling_mode"] == "nearest_16x16"
    assert m1_cfg["feature_schema_source"] == "configs/m4_hybrid.yaml"
    assert resolve_repo_path(m1_cfg["feature_schema_source"]).is_file()
    assert set(m1_cfg["feature_groups"]) == {"swir_thermal", "burn_interference", "s5p_aerosol"}
    assert "spatial_dl" not in m1_cfg["feature_groups"]
    assert m1_cfg["cv_for_trees_and_threshold"]["split"] == "train"

    m2_cfg = load_config("configs/m2_unet.yaml")
    assert m2_cfg["architecture"]["in_channels"] == 12
    assert m2_cfg["architecture"]["optical_bands_only"] is True
    assert m2_cfg["architecture"]["decoder_module"] == "custom_efpm_eca"
    assert m2_cfg["loss"]["name"] == "focal_tversky"
    assert m2_cfg["loss"]["tversky_alpha"] == pytest.approx(0.3)
    assert m2_cfg["loss"]["tversky_beta"] == pytest.approx(0.7)
    assert m2_cfg["loss"]["tversky_gamma"] == pytest.approx(0.75)
    assert m2_cfg["loss"]["focal_weight"] == pytest.approx(0.5)
    assert m2_cfg["loss"]["tversky_weight"] == pytest.approx(0.5)
    assert m2_cfg["loss"]["focal_alpha"] == pytest.approx(0.75)
    assert m2_cfg["loss"]["focal_gamma"] == pytest.approx(2.0)
    assert "with_tv" not in m2_cfg["ablations"]
    assert "tv_weight" not in m2_cfg["loss"]
    assert m2_cfg["oof"]["strategy"] == "scene_2fold"
    assert m2_cfg["inference"]["fixed_threshold"] == pytest.approx(0.50)
    assert m2_cfg["inference"]["oof_threshold_tuning"]["enabled"] is True
    assert m2_cfg["inference"]["oof_threshold_tuning"]["strategy"] == "scene_2fold_oof"
    assert m2_cfg["inference"]["oof_threshold_tuning"]["split"] == "train"
    m2_no_eca = _deep_merge(m2_cfg, m2_cfg["ablations"]["without_eca"])
    assert m2_no_eca["architecture"]["decoder_module"] == "custom_efpm_no_eca"
    m2_bce = _deep_merge(m2_cfg, m2_cfg["ablations"]["bce_only"])
    assert m2_bce["loss"]["name"] == "bce_with_logits"

    m3_cfg = load_config("configs/m3_galileo.yaml")
    assert m3_cfg["optional_ablation"] is True
    assert m3_cfg["galileo"]["band_indices"] == base["bands"]["galileo_10band_indices"]
    assert m3_cfg["galileo"]["code_subpath"] == "single_file_galileo.py"
    assert m3_cfg["galileo"]["normalization_subpath"] == "config/normalization.json"
    assert m3_cfg["galileo"]["weights_subpath"] == "models/tiny"
    assert m3_cfg["galileo"]["tiles_per_axis"] == 8
    assert 0 <= m3_cfg["galileo"]["fixed_month"] <= 11
    assert 1 <= m3_cfg["galileo"]["patch_size"] <= 4

    m4_cfg = load_config("configs/m4_hybrid.yaml")
    assert m4_cfg["features"]["grid_mode"] == "cell_160m"
    assert m4_cfg["features"]["upsampling_mode"] == "nearest_16x16"
    assert m1_cfg["grid"]["mode"] == m4_cfg["features"]["grid_mode"]
    assert m1_cfg["grid"]["cell_size_px"] == m4_cfg["features"]["cell_size_px"]
    assert m1_cfg["grid"]["upsampling_mode"] == m4_cfg["features"]["upsampling_mode"]
    assert sum(len(m4_cfg["features"]["groups"][g]) for g in m1_cfg["feature_groups"]) == 26
    assert m4_cfg["features"]["s5p_parquet_scale"] == "raw_uvai"
    assert "fallback_grid_mode" not in m4_cfg["features"]
    assert "optional_ablations" not in m4_cfg
    assert m4_cfg["cv_for_trees_and_threshold"]["split"] == "train"

    m5_cfg = load_config("configs/m5_uq_xai.yaml")
    m4_groups = m4_cfg["features"]["groups"]
    m5_groups = m5_cfg["treeshap"]["groups"]
    assert set(m4_groups.keys()) == set(m5_groups)
    all_m4_feats: list[str] = []
    for gname, feats in m4_groups.items():
        assert len(feats) > 0, f"Empty feature group: {gname}"
        all_m4_feats.extend(feats)
    assert len(all_m4_feats) == len(set(all_m4_feats)) == 37
    assert m5_cfg["treeshap"]["include_galileo_in_group"] == "spatial_dl"
    assert m5_cfg["treeshap"]["prevalence_weights"] == "scene4_stratum_fractions"
    assert m5_cfg["treeshap"]["additivity_atol"] == pytest.approx(1e-4)
    assert m5_cfg["conformal"]["use_mapie"] is False
    assert m5_cfg["conformal"]["encode_sets_as_bool_masks"] is True
    assert m5_cfg["conformal"]["claim_out_of_region_guarantee"] is False
    assert set(m5_cfg["conformal"]["primary_cal_modes"]).issubset(set(m5_cfg["conformal"]["cal_modes"]))
    assert m5_cfg["conformal"]["primary_cal_modes"] == [
        "marginal_lac",
        "mondrian_class_conditional",
    ]
    assert m5_cfg["conformal"]["smoke_regime"]["shift_diagnostic_always_enabled"] is True
    assert m5_cfg["conformal"]["smoke_regime"]["block_size_px_1km"] == 100
    assert m5_cfg["conformal"]["smoke_regime"]["min_stratum_blocks_1km"] >= 30

    for rel_dir in (
        "src/data",
        "src/features",
        "src/models",
        "src/uq_xai",
        "src/eval",
        "src/utils",
        "configs",
        "tests",
        "data/downloads",
        "data/raw/sen2fire",
        "data/reference_baseline",
        "data/pretrained/galileo_tiny",
        "data/features",
        "outputs/checkpoints",
        "outputs/predictions",
        "outputs/tables",
        "outputs/figures",
        "outputs/logs",
    ):
        assert resolve_repo_path(rel_dir).is_dir(), f"Missing directory: {rel_dir}"

    assert (REPO_ROOT / "requirements.txt").is_file()
    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required_rule in (
        "data/",
        "papers/",
        "EXTRA_RESEARCH/",
        "Selected_11_Research_Papers/*.pdf",
        "outputs/checkpoints/",
        "outputs/predictions/",
        "outputs/logs/",
        "*.npz",
        "*.parquet",
        "*.db",
        "*.pth",
        "__pycache__/",
    ):
        assert required_rule in gitignore_text


def test_hardware_profile_selection() -> None:
    """Verify hardware profile classification thresholds aligned with free VRAM."""
    assert select_hardware_profile(False, None) == "cpu_tabular_uq"
    assert select_hardware_profile(True, 2.0) == "cpu_tabular_uq"
    assert select_hardware_profile(True, 8.0) == "gpu_small_crop_fp16"
    assert select_hardware_profile(True, 15.0) == "gpu_t4_fp16"


def test_preflight_python_version_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify preflight accepts Python 3.12 (with RuntimeWarning) and rejects <3.10 or >=3.13."""
    import src.utils.preflight as preflight_mod

    monkeypatch.setattr(preflight_mod, "check_required_packages", lambda: {"numpy": "test"})

    monkeypatch.setattr(preflight_mod.sys, "version_info", (3, 12, 4, "final", 0))
    with pytest.warns(RuntimeWarning, match="local reference environment"):
        res = preflight_mod.run_preflight()
    assert res["packages"] == {"numpy": "test"}
    assert "hardware_profile" in res["hardware"]

    for bad_ver in ((3, 9, 18, "final", 0), (3, 13, 0, "final", 0)):
        monkeypatch.setattr(preflight_mod.sys, "version_info", bad_ver)
        with pytest.raises(RuntimeError, match="Expected Python 3.10–3.12"):
            preflight_mod.run_preflight()


def test_dl_stack_smoke() -> None:
    """Verify PyTorch, smp optical 12-ch forward pass, encoder stages, smp ValueError for efpm_eca, and einops."""
    import einops
    import segmentation_models_pytorch as smp
    import torch

    with pytest.raises(ValueError, match="efpm_eca"):
        smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights=None,
            in_channels=12,
            classes=1,
            decoder_attention_type="efpm_eca",
        )

    model = smp.Unet(encoder_name="mobilenet_v2", encoder_weights=None, in_channels=12, classes=1)
    model.eval()
    x = torch.randn(2, 12, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert tuple(y.shape) == (2, 1, 64, 64)
    assert torch.isfinite(y).all()

    # Verify M2 MobileNetV2 12-ch features[1:] [H/2..H/32] contract
    mbv2_enc = smp.encoders.get_encoder("mobilenet_v2", in_channels=12, depth=5, weights=None)
    mbv2_enc.eval()
    with torch.no_grad():
        mbv2_feats = mbv2_enc(torch.randn(1, 12, 64, 64))[1:]
    assert [tuple(f.shape[1:]) for f in mbv2_feats] == [
        (16, 32, 32),
        (24, 16, 16),
        (32, 8, 8),
        (96, 4, 4),
        (1280, 2, 2),
    ]

    # Verify B_DAFDM VGG16 5-stage [H, H/2, H/4, H/8, H/16] skip contract (do NOT drop 64@H!)
    vgg_enc = smp.encoders.get_encoder("vgg16", in_channels=3, depth=5, weights=None)
    vgg_enc.eval()
    with torch.no_grad():
        vgg_feats = vgg_enc(torch.randn(1, 3, 64, 64))[:5]
    assert [tuple(f.shape[1:]) for f in vgg_feats] == [
        (64, 64, 64),
        (128, 32, 32),
        (256, 16, 16),
        (512, 8, 8),
        (512, 4, 4),
    ]

    tiled = einops.rearrange(x[:, :10], "b c (nh h) (nw w) -> (b nh nw) c h w", h=32, w=32)
    assert tuple(tiled.shape) == (8, 10, 32, 32)


def test_m2_focal_tversky_numerical_stability() -> None:
    """Verify M2's 8-parameter focal_tversky loss stays finite in fp16->fp32 across edge cases."""
    import torch
    import torch.nn.functional as F

    cfg = load_config("configs/m2_unet.yaml")
    loss_cfg = cfg["loss"]
    eps = float(cfg["bands"]["eps"])

    def focal_tversky(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z = logits.float()
        y = targets.float()
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = y * loss_cfg["focal_alpha"] + (1.0 - y) * (1.0 - loss_cfg["focal_alpha"])
        l_focal = (alpha_t * ((1.0 - pt) ** loss_cfg["focal_gamma"]) * bce).mean()
        p = torch.sigmoid(z)
        tp = (p * y).sum()
        fp = (p * (1.0 - y)).sum()
        fn = ((1.0 - p) * y).sum()
        ti = tp / (tp + loss_cfg["tversky_alpha"] * fp + loss_cfg["tversky_beta"] * fn + eps)
        l_ft = torch.clamp(1.0 - ti, min=eps) ** loss_cfg["tversky_gamma"]
        return loss_cfg["focal_weight"] * l_focal + loss_cfg["tversky_weight"] * l_ft

    for logits_val, target_val in ((30.0, 1.0), (-30.0, 0.0), (0.2, 1.0), (-1.5, 0.0)):
        z = torch.full((2, 1, 32, 32), logits_val, dtype=torch.float16, requires_grad=True)
        y = torch.full((2, 1, 32, 32), target_val, dtype=torch.float32)
        loss = focal_tversky(z, y)
        loss.backward()
        assert torch.isfinite(loss)
        assert z.grad is not None and torch.isfinite(z.grad).all()


def test_tabular_shap_conformal_parquet_sqlite_smoke(tmp_path: Path) -> None:
    """Verify LightGBM, XGBoost (400-tree float32 drift < 1e-4), NumPy Conformal UQ, Parquet, SQLite."""
    import lightgbm as lgb
    import matplotlib
    import pandas as pd
    import shap
    import xgboost as xgb
    from sklearn.metrics import average_precision_score

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    X = rng.normal(size=(400, 8)).astype(np.float32)
    logits = 1.5 * X[:, 0] - 0.8 * X[:, 1]
    y = (logits > 1.2).astype(np.int32)

    lgbm_model = lgb.LGBMClassifier(n_estimators=40, max_depth=3, random_state=42, verbose=-1)
    lgbm_model.fit(X[:240], y[:240])
    lgbm_probs = lgbm_model.predict_proba(X[240:])[:, 1]
    assert 0.0 <= average_precision_score(y[240:], lgbm_probs) <= 1.0

    xgb_model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=4,
        tree_method="hist",
        eval_metric="aucpr",
        random_state=42,
    )
    xgb_model.fit(X[:240], y[:240])
    xgb_probs = xgb_model.predict_proba(X[240:])[:, 1]
    assert 0.0 <= average_precision_score(y[240:], xgb_probs) <= 1.0

    # Exact TreeSHAP additivity check in log-odds space (atol=1e-4 for 400-tree XGBoost float32 drift)
    explainer_xgb = shap.TreeExplainer(xgb_model, feature_perturbation="tree_path_dependent")
    shap_xgb = np.asarray(explainer_xgb.shap_values(X[240:280]))
    base_xgb = float(np.asarray(explainer_xgb.expected_value).reshape(-1)[0])
    raw_xgb = xgb_model.predict(X[240:280], output_margin=True)
    np.testing.assert_allclose(base_xgb + shap_xgb.sum(axis=1), raw_xgb, atol=1e-4)

    explainer_lgb = shap.TreeExplainer(lgbm_model, feature_perturbation="tree_path_dependent")
    raw_sv_lgb = explainer_lgb.shap_values(X[240:280])
    if isinstance(raw_sv_lgb, list):
        shap_lgb = np.asarray(raw_sv_lgb[-1])
    else:
        arr_sv_lgb = np.asarray(raw_sv_lgb)
        shap_lgb = arr_sv_lgb[:, :, -1] if arr_sv_lgb.ndim == 3 else arr_sv_lgb
    base_lgb = float(np.asarray(explainer_lgb.expected_value).reshape(-1)[-1])
    raw_lgbm = lgbm_model.predict(X[240:280], raw_score=True)
    np.testing.assert_allclose(base_lgb + shap_lgb.sum(axis=1), raw_lgbm, atol=1e-4)

    # Vectorized NumPy Split Conformal (Marginal LAC + Class-Mondrian + Bool-Mask Encoding)
    cal_probs = xgb_probs[:80]
    cal_y = y[240:320]
    cal_scores = 1.0 - np.where(cal_y == 1, cal_probs, 1.0 - cal_probs)
    n_cal = len(cal_scores)
    q_level = min(np.ceil((n_cal + 1) * 0.90) / n_cal, 1.0)
    q_hat = float(np.quantile(cal_scores, q_level, method="higher"))
    assert 0.0 <= q_hat <= 1.0

    q_class: dict[int, float] = {}
    for cls in (0, 1):
        sub = cal_scores[cal_y == cls]
        ql = min(np.ceil((len(sub) + 1) * 0.90) / len(sub), 1.0)
        q_class[cls] = float(np.quantile(sub, ql, method="higher"))
    assert all(0.0 <= v <= 1.0 for v in q_class.values())

    test_p = xgb_probs[80:]
    in_set_0 = (1.0 - test_p) >= (1.0 - q_class[0])
    in_set_1 = test_p >= (1.0 - q_class[1])
    pred_sets = [{c for c, pc in ((0, 1.0 - p), (1, p)) if pc >= 1.0 - q_class[c]} for p in test_p]
    assert all(s in (set(), {0}, {1}, {0, 1}) for s in pred_sets)
    assert all(((0 in s) == bool(b0)) and ((1 in s) == bool(b1)) for s, b0, b1 in zip(pred_sets, in_set_0, in_set_1))

    # Parquet round-trip
    parquet_path = tmp_path / "smoke.parquet"
    df = pd.DataFrame({"p": xgb_probs.astype(np.float32), "y": y[240:]})
    df.to_parquet(parquet_path, index=False)
    loaded = pd.read_parquet(parquet_path)
    assert len(loaded) == len(df)

    # SQLite foreign keys + CHECK constraint
    db_path = tmp_path / "smoke.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            "CREATE TABLE norm_check (split TEXT CHECK (split = 'train'), val REAL NOT NULL);"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO norm_check VALUES ('test', 1.0);")

    # Headless Matplotlib PNG export
    fig_path = tmp_path / "smoke.png"
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot(xgb_probs[:10])
    fig.savefig(fig_path, dpi=100)
    plt.close(fig)
    assert fig_path.stat().st_size > 0
