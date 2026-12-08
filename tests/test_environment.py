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
        "pillow",
        "tifffile",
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
    """Verify YAML configs, Fusioka/CalFire invariants, anti-leakage settings, and .gitignore."""
    base = load_config()
    assert base["project"]["name"] == "conformal_active_fire_mldl"
    assert base["project"]["seed"] == 42
    assert base["bands"]["core_bands"] == ["B12", "B11", "B8A"]
    assert base["bands"]["core_count"] == 3
    assert base["bands"]["eps"] == pytest.approx(1e-8)
    assert base["bands"]["reflectance_floor"] == pytest.approx(0.0)
    assert base["bands"]["l1c_saturation_dn"] == 65535
    assert base["bands"]["calfire_saturation_uint8"] == 255
    assert base["runtime"]["max_active_outputs_mb"] == pytest.approx(200.0)
    assert base["runtime"]["prediction_storage_dtype"] == "float16"

    ds = base["datasets"]
    assert ds["fusioka_s2"]["expected_tiles"] == 26
    assert ds["fusioka_s2"]["expected_patches"] == 12584
    assert ds["fusioka_s2"]["expected_valid_patches"] == 11983
    assert ds["fusioka_s2"]["expected_jointly_valid_patches"] == 11978
    assert ds["fusioka_seamlines"]["expected_patches"] == 1278
    assert ds["calfire_s2_25fires"]["expected_fires"] == 25
    assert ds["calfire_s2_25fires"]["human_reviewed_test_chips"] == 233

    splits = base["splits"]
    assert splits["cv_strategy"] == "tile_cluster_disjoint_5fold"
    assert splits["num_folds"] == 5
    assert splits["num_clusters"] == 24
    assert ["T52WES", "T52VFQ"] in splits["locked_close_pairs"]
    assert ["T39TWN", "T39UXT"] in splits["locked_close_pairs"]
    assert splits["never_use_upstream_mixed_folds"] is True

    for stage_cfg in (
        "configs/b_dafdm.yaml",
        "configs/m1_tabular.yaml",
        "configs/m2_unet.yaml",
        "configs/m4_hybrid.yaml",
        "configs/m5_uq_xai.yaml",
    ):
        merged = load_config(stage_cfg)
        assert len(compute_config_hash(merged)) == 16

    bdafdm_cfg = load_config("configs/b_dafdm.yaml")
    assert bdafdm_cfg["inputs"]["bands"] == ["B12", "B11", "B8A"]
    assert bdafdm_cfg["architecture"]["encoder_stages"] == 5
    assert bdafdm_cfg["architecture"]["decoder_module"] == "custom_efpm_eca"
    assert bdafdm_cfg["inference"]["fixed_threshold"] == pytest.approx(0.50)

    m1_cfg = load_config("configs/m1_tabular.yaml")
    assert m1_cfg["grid"]["mode"] == "native_20m_pixel"
    assert m1_cfg["grid"]["cell_size_px"] == 1
    assert m1_cfg["feature_schema_source"] == "configs/m4_hybrid.yaml"
    assert resolve_repo_path(m1_cfg["feature_schema_source"]).is_file()
    assert set(m1_cfg["feature_groups"]) == {"swir_physics", "local_contrast_texture"}
    assert "dl_spatial" not in m1_cfg["feature_groups"]
    assert m1_cfg["cv_for_trees_and_threshold"]["split"] == "outer_train"

    m2_cfg = load_config("configs/m2_unet.yaml")
    assert m2_cfg["architecture"]["encoder_name"] == "resnet18"
    assert m2_cfg["architecture"]["in_channels"] == 3
    assert m2_cfg["architecture"]["bands"] == ["B12", "B11", "B8A"]
    assert m2_cfg["loss"]["name"] == "focal_tversky"
    assert m2_cfg["loss"]["focal_weight"] == pytest.approx(0.5)
    assert m2_cfg["loss"]["tversky_weight"] == pytest.approx(0.5)
    assert m2_cfg["oof"]["strategy"] == "inner_cluster_4fold"
    m2_bd = _deep_merge(m2_cfg, m2_cfg["ablations"]["bce_plus_dice"])
    assert m2_bd["loss"]["name"] == "bce_plus_dice"

    m4_cfg = load_config("configs/m4_hybrid.yaml")
    assert m4_cfg["features"]["grid_mode"] == "native_20m_pixel"
    assert m1_cfg["grid"]["mode"] == m4_cfg["features"]["grid_mode"]
    assert sum(len(m4_cfg["features"]["groups"][g]) for g in m1_cfg["feature_groups"]) == 13
    assert m4_cfg["cv_for_trees_and_threshold"]["split"] == "outer_train"

    m5_cfg = load_config("configs/m5_uq_xai.yaml")
    m4_groups = m4_cfg["features"]["groups"]
    m5_groups = m5_cfg["treeshap"]["groups"]
    assert set(m4_groups.keys()) == set(m5_groups)
    all_m4_feats: list[str] = []
    for gname, feats in m4_groups.items():
        assert len(feats) > 0, f"Empty feature group: {gname}"
        all_m4_feats.extend(feats)
    assert len(all_m4_feats) == len(set(all_m4_feats)) == 18
    assert m5_cfg["treeshap"]["compare_stages"] == ["M1", "M4"]
    assert m5_cfg["treeshap"]["leave_one_group_out_ablation"] is True
    assert m5_cfg["treeshap"]["additivity_atol"] == pytest.approx(1e-4)
    assert m5_cfg["conformal"]["use_mapie"] is False
    assert m5_cfg["conformal"]["encode_sets_as_bool_masks"] is True
    assert m5_cfg["conformal"]["nonempty_rule"] == "route_empty_to_review"
    assert m5_cfg["conformal"]["claim_out_of_region_guarantee"] is False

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
        "data/raw/fusioka_s2",
        "data/raw/fusioka_seamlines",
        "data/raw/calfire_s2_25fires",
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
        "Selected_13_Research_Papers/*.pdf",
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
    """Verify PyTorch, 3-band ResNet18-UNet, B_DAFDM VGG16 5-stage contract, and smp ValueError."""
    import segmentation_models_pytorch as smp
    import torch

    with pytest.raises(ValueError, match="efpm_eca"):
        smp.Unet(
            encoder_name="vgg16",
            encoder_weights=None,
            in_channels=3,
            classes=1,
            decoder_attention_type="efpm_eca",
        )

    model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=1)
    model.eval()
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        y = model(x)
    assert tuple(y.shape) == (2, 1, 256, 256)
    assert torch.isfinite(y).all()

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


def test_m2_focal_tversky_numerical_stability() -> None:
    """Verify M2 focal_tversky loss stays finite in fp16->fp32 across extreme edge cases."""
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
    """Verify LightGBM, XGBoost TreeSHAP (atol=1e-4), non-empty 3-way Conformal, Parquet, SQLite."""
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

    # Exact TreeSHAP additivity check in log-odds space (atol=1e-4 for 400-tree float32 drift)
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

    # Non-Empty 3-Way Class-Mondrian Conformal Triage ({0} Safe / {0,1} Review / {1} Fire)
    cal_probs = xgb_probs[:80]
    cal_y = y[240:320]
    cal_scores = 1.0 - np.where(cal_y == 1, cal_probs, 1.0 - cal_probs)
    q_class: dict[int, float] = {}
    for cls in (0, 1):
        sub = cal_scores[cal_y == cls]
        ql = min(np.ceil((len(sub) + 1) * 0.90) / len(sub), 1.0)
        q_class[cls] = float(np.quantile(sub, ql, method="higher"))

    # Verify empty-set routing on a synthetic grid covering [0, 1] including forced empty gap
    grid_p = np.linspace(0.0, 1.0, 21)
    q0_gap, q1_gap = 0.30, 0.30  # raw_0: p <= 0.30, raw_1: p >= 0.70 -> raw empty in (0.30, 0.70)
    raw_0 = grid_p <= q0_gap
    raw_1 = grid_p >= (1.0 - q1_gap)
    neither = (~raw_0) & (~raw_1)
    assert neither.any()
    in_set_0 = raw_0 | neither
    in_set_1 = raw_1 | neither
    assert not ((~in_set_0) & (~in_set_1)).any()

    # Verify calibration thresholds on model probabilities
    test_p = xgb_probs[80:]
    t_raw_0 = (1.0 - test_p) >= (1.0 - q_class[0])
    t_raw_1 = test_p >= (1.0 - q_class[1])
    t_neither = (~t_raw_0) & (~t_raw_1)
    t_in_0 = t_raw_0 | t_neither
    t_in_1 = t_raw_1 | t_neither
    assert not ((~t_in_0) & (~t_in_1)).any()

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
            "CREATE TABLE norm_check (split TEXT CHECK (split = 'outer_train'), val REAL NOT NULL);"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO norm_check VALUES ('outer_test', 1.0);")

    # Headless Matplotlib PNG export
    fig_path = tmp_path / "smoke.png"
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot(xgb_probs[:10])
    fig.savefig(fig_path, dpi=100)
    plt.close(fig)
    assert fig_path.stat().st_size > 0

    # Multi-band uint16 GeoTIFF read/write smoke via tifffile (no GDAL/rasterio)
    import tifffile

    tif_path = tmp_path / "smoke_6band_u16.tif"
    arr_u16 = np.full((16, 16, 6), 12000, dtype=np.uint16)
    tifffile.imwrite(tif_path, arr_u16)
    loaded_u16 = tifffile.imread(tif_path)
    assert loaded_u16.shape == (16, 16, 6)
    assert loaded_u16.dtype == np.uint16
    assert int(loaded_u16[0, 0, 0]) == 12000
