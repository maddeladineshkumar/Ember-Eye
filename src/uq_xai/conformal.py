"""Phase 5 (M5a): Non-empty 3-way conformal fire triage with strict anti-leakage audits.

Implements vectorized NumPy Marginal and Class-Mondrian non-empty 3-way conformal
triage (``{0} Safe / {0,1} Review / {1} Fire``) at configured error levels without MAPIE,
evaluating empirical pixel (``pixel_20m``), patch (``patch_256``), and cluster/scene macro
(``cluster_scene_macro``) diagnostics on Fusioka outer-test folds, Seamlines OOD, and
CalFire (with distributed SWIR-rule mask agreement strictly separated from the 233-chip
analyst review).

Critical safety gate:
Before calibrating or writing any Phase 5 output or ``conformal_audit`` DB record,
:func:`audit_checkout_calibration_suitability` verifies that calibration predictions cover
the full valid-pixel population of ``outer_train`` and that no held-out calibration cluster
influenced Stage-1 M2 checkpoint selection (``best_epoch``), Stage-2 GBDT tree counts
(``tuned_n_trees``), threshold tuning, or any other model choice. If saved predictions fail
suitability and full-population clean calibration cannot be generated reliably without
breaking existing Phase 2-4 provenance, :class:`CalibrationBlockedError` is raised and
no outputs or registry rows are modified.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import label as ndimage_label

from src.data.registry import (
    audit_registry,
    connect_registry,
    init_registry,
    insert_conformal_audit,
    upsert_experiment_run,
    utc_now_iso,
)
from src.eval.metrics import (
    METRIC_CONTRACT_VERSION,
    STRUCT_8,
    compute_binary_metrics_from_counts,
)
from src.utils.config import REPO_ROOT, compute_config_hash, load_config, resolve_repo_path
from src.utils.preflight import inspect_hardware

CALIBRATION_MODES: tuple[str, str] = (
    "marginal_nonempty_triage",
    "mondrian_class_conditional_nonempty",
)
EVAL_UNITS: tuple[str, str, str] = (
    "pixel_20m",
    "patch_256",
    "cluster_scene_macro",
)
COVERAGE_CLAIM = "empirical_only_spatial_dependence"
M4_MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("M4", "hybrid_unet_20m_lightgbm", "lightgbm"),
    ("M4", "hybrid_unet_20m_xgboost", "xgboost"),
)


class CalibrationBlockedError(RuntimeError):
    """Raised when Phase 5 calibration cannot proceed cleanly and reliably."""

    def __init__(self, message: str, audit_report: dict[str, Any]) -> None:
        super().__init__(message)
        self.audit_report = audit_report


def compute_conformal_order_index(n: int, alpha: float) -> int:
    """Compute exact finite-sample order index ``k = min(ceil((n + 1) * (1 - alpha)), n)``."""
    n_int = int(n)
    alpha_f = float(alpha)
    if n_int < 1:
        raise ValueError(f"Calibration sample size n must be >= 1, got {n_int}")
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha_f}")
    k_raw = math.ceil(Decimal(n_int + 1) * (Decimal("1") - Decimal(str(alpha_f))))
    return int(min(max(k_raw, 1), n_int))


def compute_higher_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute the exact ``k/n`` ``method='higher'`` nonconformity quantile without MAPIE."""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Cannot compute conformal quantile on empty score array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite nonconformity scores encountered")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("Nonconformity scores s = 1 - p must lie in [0, 1]")
    n = int(arr.size)
    k = compute_conformal_order_index(n, alpha)
    q_level = float(k / n)
    q_hat = float(np.quantile(arr, q_level, method="higher"))
    return float(np.clip(q_hat, 0.0, 1.0))


def compute_nonconformity_scores(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Compute ``s_i = 1 - p_hat(y_i | x_i)`` for binary labels ``y_i in {0, 1}``."""
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(probs, dtype=np.float64)
    if y_arr.shape != p_arr.shape:
        raise ValueError(f"Label shape {y_arr.shape} != prob shape {p_arr.shape}")
    if p_arr.size == 0:
        raise ValueError("Cannot compute nonconformity scores on empty arrays")
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("Non-finite probability values encountered")
    if np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError("Probabilities must lie in [0, 1]")
    if not np.all(np.isin(y_arr, (0, 1))):
        raise ValueError("Binary labels must be in {0, 1}")
    y_bool = y_arr.astype(bool)
    return np.where(y_bool, 1.0 - p_arr, p_arr).astype(np.float64, copy=False)


def calibrate_conformal_quantiles(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    *,
    alpha: float,
    cal_mode: str,
) -> dict[str, Any]:
    """Calibrate marginal or class-Mondrian quantiles strictly from calibration pixels."""
    if cal_mode not in CALIBRATION_MODES:
        raise ValueError(f"Unsupported cal_mode={cal_mode!r}; expected one of {CALIBRATION_MODES}")
    y_arr = np.asarray(y_cal).ravel()
    p_arr = np.asarray(p_cal, dtype=np.float64).ravel()
    if y_arr.shape != p_arr.shape:
        raise ValueError(f"y_cal shape {y_arr.shape} != p_cal shape {p_arr.shape}")
    if y_arr.size == 0:
        raise ValueError("Calibration arrays must be non-empty")

    scores = compute_nonconformity_scores(y_arr, p_arr)
    y_bool = y_arr.astype(bool)
    n_total = int(y_arr.size)
    n_fire = int(np.count_nonzero(y_bool))
    n_nonfire = n_total - n_fire

    if cal_mode == "marginal_nonempty_triage":
        k_shared = compute_conformal_order_index(n_total, alpha)
        q_shared = compute_higher_quantile(scores, alpha)
        q_hat_0 = q_shared
        q_hat_1 = q_shared
        k_0 = k_shared
        k_1 = k_shared
    else:
        if n_nonfire == 0 or n_fire == 0:
            raise ValueError(
                f"Class-Mondrian calibration requires both classes; got n_nonfire={n_nonfire}, n_fire={n_fire}"
            )
        scores_0 = scores[~y_bool]
        scores_1 = scores[y_bool]
        k_0 = compute_conformal_order_index(n_nonfire, alpha)
        k_1 = compute_conformal_order_index(n_fire, alpha)
        q_hat_0 = compute_higher_quantile(scores_0, alpha)
        q_hat_1 = compute_higher_quantile(scores_1, alpha)

    return {
        "cal_mode": cal_mode,
        "alpha": float(alpha),
        "quantile_method": "higher",
        "use_mapie": False,
        "q_hat_0": float(q_hat_0),
        "q_hat_1": float(q_hat_1),
        "n_cal_total": n_total,
        "n_cal_nonfire": n_nonfire,
        "n_cal_fire": n_fire,
        "k_0": int(k_0),
        "k_1": int(k_1),
    }


def _higher_quantile_zero_based_index(n: int, alpha: float) -> int:
    """Return exact 0-based index matching ``np.quantile(scores, k/n, method='higher')``."""
    k = compute_conformal_order_index(n, alpha)
    q_level = float(k / n)
    return min(max(math.ceil(q_level * (n - 1)), 0), n - 1)


class _ScoreBinStore:
    """Bounded-memory score store supporting RAM or binary disk streaming with top-16-bit index."""

    def __init__(
        self,
        *,
        disk_path: Path | None = None,
        spill_threshold: int = 0,
        read_chunk_elems: int = 2_000_000,
    ) -> None:
        self.disk_path = Path(disk_path) if disk_path is not None else None
        self.spill_threshold = int(spill_threshold)
        self.read_chunk_elems = int(read_chunk_elems)
        self.count = 0
        self.hist_p48 = np.zeros(65536, dtype=np.int64)
        self._ram_chunks: list[np.ndarray] = []
        self._ram_count = 0
        self._file: Any = None
        self._closed_writer = False

    def _ensure_disk_file(self) -> None:
        if self._file is not None or self.disk_path is None:
            return
        self.disk_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.disk_path.open("wb")
        for chunk in self._ram_chunks:
            chunk.tofile(self._file)
        self._ram_chunks.clear()
        self._ram_count = 0

    def append(self, arr_f64: np.ndarray) -> None:
        if arr_f64.size == 0:
            return
        arr = np.ascontiguousarray(arr_f64, dtype=np.float64).ravel()
        arr = np.where(arr == 0.0, 0.0, arr)
        u64 = arr.view(np.uint64)
        self.hist_p48 += np.bincount(u64 >> 48, minlength=65536)
        self.count += int(arr.size)

        if self._file is not None:
            arr.tofile(self._file)
        elif self.disk_path is not None and (self._ram_count + arr.size > self.spill_threshold):
            self._ensure_disk_file()
            arr.tofile(self._file)
        else:
            self._ram_chunks.append(arr)
            self._ram_count += int(arr.size)

    def finish_writing(self) -> None:
        if self._file is not None and not self._closed_writer:
            self._file.flush()
            self._file.close()
            self._file = None
            self._closed_writer = True

    def iter_u64_chunks(self):
        self.finish_writing()
        if self._ram_chunks:
            for c in self._ram_chunks:
                yield c.view(np.uint64)
        elif self.disk_path is not None and self.disk_path.is_file() and self.count > 0:
            with self.disk_path.open("rb") as fh:
                while True:
                    arr = np.fromfile(fh, dtype=np.float64, count=self.read_chunk_elems)
                    if arr.size == 0:
                        break
                    yield arr.view(np.uint64)

    def cleanup(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            finally:
                self._file = None
        self._ram_chunks.clear()
        if self.disk_path is not None and self.disk_path.exists():
            self.disk_path.unlink(missing_ok=True)


def _select_order_stats_radix(
    *,
    s0_store: _ScoreBinStore,
    s1_store: _ScoreBinStore,
    queries: Sequence[tuple[str, bool, int]],
    max_ram_gather_elems: int = 2_000_000,
) -> dict[str, float]:
    """Resolve multiple exact ``float64`` order statistics across ``s0`` / ``s0 U s1`` in bounded RAM."""
    if not queries:
        return {}

    hist_s0_p48 = s0_store.hist_p48
    hist_union_p48 = hist_s0_p48 + s1_store.hist_p48

    results: dict[str, float] = {}
    pending: list[dict[str, Any]] = []
    for name, include_s1, target_idx in queries:
        hist0 = hist_union_p48 if include_s1 else hist_s0_p48
        cs = np.cumsum(hist0)
        b = int(np.searchsorted(cs, target_idx, side="right"))
        before_b = int(cs[b - 1]) if b > 0 else 0
        bucket_cnt = int(hist0[b])
        if bucket_cnt <= 0:
            raise RuntimeError(f"Empty radix bucket for query {name} idx={target_idx}")
        pending.append(
            {
                "name": name,
                "include_s1": bool(include_s1),
                "rem_idx": int(target_idx) - before_b,
                "lo_u64": b << 48,
                "hi_u64": (b << 48) + ((1 << 48) - 1),
                "bucket_cnt": bucket_cnt,
            }
        )

    def _gather_and_partition(ready: list[dict[str, Any]]) -> None:
        if not ready:
            return
        buffers: dict[str, list[np.ndarray]] = {q["name"]: [] for q in ready}
        need_s1 = any(q["include_s1"] for q in ready)
        for u64_chunk in s0_store.iter_u64_chunks():
            for q in ready:
                m = (u64_chunk >= np.uint64(q["lo_u64"])) & (u64_chunk <= np.uint64(q["hi_u64"]))
                if np.any(m):
                    buffers[q["name"]].append(u64_chunk[m].view(np.float64).copy())
        if need_s1:
            for u64_chunk in s1_store.iter_u64_chunks():
                for q in ready:
                    if not q["include_s1"]:
                        continue
                    m = (u64_chunk >= np.uint64(q["lo_u64"])) & (u64_chunk <= np.uint64(q["hi_u64"]))
                    if np.any(m):
                        buffers[q["name"]].append(u64_chunk[m].view(np.float64).copy())
        for q in ready:
            parts = buffers[q["name"]]
            arr = np.concatenate(parts) if len(parts) > 1 else parts[0]
            if arr.size != q["bucket_cnt"]:
                raise RuntimeError(
                    f"Collected {arr.size} scores != expected bucket_cnt {q['bucket_cnt']} for {q['name']}"
                )
            kth = int(q["rem_idx"])
            part = np.partition(arr, kth)
            results[q["name"]] = float(np.clip(float(part[kth]), 0.0, 1.0))

    ready_now = [q for q in pending if q["bucket_cnt"] <= max_ram_gather_elems]
    wide_next = [q for q in pending if q["bucket_cnt"] > max_ram_gather_elems]
    _gather_and_partition(ready_now)

    for shift in (32, 16, 0):
        if not wide_next:
            break
        hists_s0 = {q["name"]: np.zeros(65536, dtype=np.int64) for q in wide_next}
        hists_s1 = {q["name"]: np.zeros(65536, dtype=np.int64) for q in wide_next if q["include_s1"]}

        for u64_chunk in s0_store.iter_u64_chunks():
            for q in wide_next:
                m = (u64_chunk >= np.uint64(q["lo_u64"])) & (u64_chunk <= np.uint64(q["hi_u64"]))
                if np.any(m):
                    sub = (u64_chunk[m] >> shift) & np.uint64(0xFFFF)
                    hists_s0[q["name"]] += np.bincount(sub.astype(np.int64, copy=False), minlength=65536)

        if hists_s1:
            for u64_chunk in s1_store.iter_u64_chunks():
                for q in wide_next:
                    if not q["include_s1"]:
                        continue
                    m = (u64_chunk >= np.uint64(q["lo_u64"])) & (u64_chunk <= np.uint64(q["hi_u64"]))
                    if np.any(m):
                        sub = (u64_chunk[m] >> shift) & np.uint64(0xFFFF)
                        hists_s1[q["name"]] += np.bincount(sub.astype(np.int64, copy=False), minlength=65536)

        next_round: list[dict[str, Any]] = []
        ready_shift: list[dict[str, Any]] = []
        for q in wide_next:
            hist_q = hists_s0[q["name"]] + (hists_s1[q["name"]] if q["include_s1"] else 0)
            cs = np.cumsum(hist_q)
            b = int(np.searchsorted(cs, q["rem_idx"], side="right"))
            before_b = int(cs[b - 1]) if b > 0 else 0
            cnt = int(hist_q[b])
            if cnt <= 0:
                raise RuntimeError(f"Empty radix bucket at shift={shift} for {q['name']}")
            new_lo = q["lo_u64"] + (b << shift)
            new_hi = new_lo + ((1 << shift) - 1)
            q_updated = {
                "name": q["name"],
                "include_s1": q["include_s1"],
                "rem_idx": q["rem_idx"] - before_b,
                "lo_u64": new_lo,
                "hi_u64": new_hi,
                "bucket_cnt": cnt,
            }
            if shift == 0:
                exact_val = float(np.array([new_lo], dtype=np.uint64).view(np.float64)[0])
                results[q["name"]] = float(np.clip(exact_val, 0.0, 1.0))
            elif cnt <= max_ram_gather_elems:
                ready_shift.append(q_updated)
            else:
                next_round.append(q_updated)

        _gather_and_partition(ready_shift)
        wide_next = next_round

    return results


class StreamingRadixQuantileCalibrator:
    """Chunked streaming full-population conformal quantile calibrator with exact ``method='higher'`` parity."""

    def __init__(
        self,
        *,
        temp_dir: Path | None = None,
        prefix: str = "cal",
        max_ram_gather_elems: int = 2_000_000,
        read_chunk_elems: int = 2_000_000,
    ) -> None:
        self.temp_dir = Path(temp_dir) if temp_dir is not None else None
        self.max_ram_gather_elems = int(max_ram_gather_elems)
        s0_path = (self.temp_dir / f"{prefix}_s0.f64.bin") if self.temp_dir is not None else None
        s1_path = (self.temp_dir / f"{prefix}_s1.f64.bin") if self.temp_dir is not None else None
        self.s0_store = _ScoreBinStore(
            disk_path=s0_path,
            spill_threshold=0 if s0_path is not None else max_ram_gather_elems,
            read_chunk_elems=read_chunk_elems,
        )
        self.s1_store = _ScoreBinStore(
            disk_path=s1_path,
            spill_threshold=max_ram_gather_elems,
            read_chunk_elems=read_chunk_elems,
        )

    def update(self, y_true: np.ndarray, probs: np.ndarray) -> None:
        """Validate and ingest a chunk of calibration labels and probabilities."""
        y_arr = np.asarray(y_true).ravel()
        p_arr = np.asarray(probs, dtype=np.float64).ravel()
        if y_arr.size == 0:
            return
        scores = compute_nonconformity_scores(y_arr, p_arr)
        y_bool = y_arr.astype(bool)
        if np.any(~y_bool):
            self.s0_store.append(scores[~y_bool])
        if np.any(y_bool):
            self.s1_store.append(scores[y_bool])

    def calibrate_all(
        self,
        *,
        alphas: Sequence[float] = (0.05, 0.10),
        cal_modes: Sequence[str] = CALIBRATION_MODES,
    ) -> dict[tuple[str, float], dict[str, Any]]:
        """Calibrate all requested ``(cal_mode, alpha)`` quantile pairs simultaneously."""
        self.s0_store.finish_writing()
        self.s1_store.finish_writing()
        n0 = int(self.s0_store.count)
        n1 = int(self.s1_store.count)
        n_total = n0 + n1
        if n_total <= 0:
            raise ValueError("Zero calibration pixels accumulated in StreamingRadixQuantileCalibrator")
        if any(m == "mondrian_class_conditional_nonempty" for m in cal_modes) and (n0 == 0 or n1 == 0):
            raise ValueError(
                f"Class-Mondrian calibration requires both classes; got n_nonfire={n0}, n_fire={n1}"
            )

        queries: list[tuple[str, bool, int]] = []
        meta_plan: list[tuple[str, float, str, int, int | None]] = []
        s1_in_ram: np.ndarray | None = None
        if n1 > 0 and self.s1_store._ram_chunks and self.s1_store._file is None and self.s1_store.disk_path is not None:
            if not self.s1_store.disk_path.exists():
                s1_in_ram = (
                    np.concatenate(self.s1_store._ram_chunks)
                    if len(self.s1_store._ram_chunks) > 1
                    else self.s1_store._ram_chunks[0]
                )
        elif n1 > 0 and self.s1_store._ram_chunks and self.s1_store.disk_path is None:
            s1_in_ram = (
                np.concatenate(self.s1_store._ram_chunks)
                if len(self.s1_store._ram_chunks) > 1
                else self.s1_store._ram_chunks[0]
            )

        for mode in cal_modes:
            if mode not in CALIBRATION_MODES:
                raise ValueError(f"Unsupported cal_mode={mode!r}")
            for a in alphas:
                alpha_f = float(a)
                if mode == "marginal_nonempty_triage":
                    qname = f"marg_{alpha_f:.4f}"
                    idx = _higher_quantile_zero_based_index(n_total, alpha_f)
                    queries.append((qname, True, idx))
                    meta_plan.append((mode, alpha_f, qname, n_total, None))
                else:
                    q0_name = f"mond0_{alpha_f:.4f}"
                    idx0 = _higher_quantile_zero_based_index(n0, alpha_f)
                    queries.append((q0_name, False, idx0))
                    if s1_in_ram is None:
                        q1_name = f"mond1_{alpha_f:.4f}"
                        idx1 = _higher_quantile_zero_based_index(n1, alpha_f)
                        # Store class-1 stream separately only if spilled to disk
                        meta_plan.append((mode, alpha_f, q0_name, q1_name, None))
                    else:
                        q1_val = compute_higher_quantile(s1_in_ram, alpha_f)
                        meta_plan.append((mode, alpha_f, q0_name, "", q1_val))

        disk_s1_queries: list[tuple[str, bool, int]] = []
        if s1_in_ram is None and n1 > 0:
            for item in meta_plan:
                if item[0] == "mondrian_class_conditional_nonempty":
                    alpha_f = item[1]
                    disk_s1_queries.append((item[3], True, _higher_quantile_zero_based_index(n1, alpha_f)))

        solved_s0_union = _select_order_stats_radix(
            s0_store=self.s0_store,
            s1_store=self.s1_store,
            queries=queries,
            max_ram_gather_elems=self.max_ram_gather_elems,
        )
        solved_s1_only: dict[str, float] = {}
        if disk_s1_queries:
            empty_s0 = _ScoreBinStore()
            solved_s1_only = _select_order_stats_radix(
                s0_store=empty_s0,
                s1_store=self.s1_store,
                queries=disk_s1_queries,
                max_ram_gather_elems=self.max_ram_gather_elems,
            )

        out: dict[tuple[str, float], dict[str, Any]] = {}
        for item in meta_plan:
            mode, alpha_f = item[0], item[1]
            if mode == "marginal_nonempty_triage":
                qname = str(item[2])
                q_shared = float(solved_s0_union[qname])
                k_shared = compute_conformal_order_index(n_total, alpha_f)
                out[(mode, alpha_f)] = {
                    "cal_mode": mode,
                    "alpha": alpha_f,
                    "quantile_method": "higher",
                    "use_mapie": False,
                    "q_hat_0": q_shared,
                    "q_hat_1": q_shared,
                    "n_cal_total": n_total,
                    "n_cal_nonfire": n0,
                    "n_cal_fire": n1,
                    "k_0": int(k_shared),
                    "k_1": int(k_shared),
                }
            else:
                q0_name, q1_name, q1_pre = str(item[2]), str(item[3]), item[4]
                q0 = float(solved_s0_union[q0_name])
                q1 = float(q1_pre) if q1_pre is not None else float(solved_s1_only[q1_name])
                out[(mode, alpha_f)] = {
                    "cal_mode": mode,
                    "alpha": alpha_f,
                    "quantile_method": "higher",
                    "use_mapie": False,
                    "q_hat_0": q0,
                    "q_hat_1": q1,
                    "n_cal_total": n_total,
                    "n_cal_nonfire": n0,
                    "n_cal_fire": n1,
                    "k_0": int(compute_conformal_order_index(n0, alpha_f)),
                    "k_1": int(compute_conformal_order_index(n1, alpha_f)),
                }
        return out

    def close(self) -> None:
        self.s0_store.cleanup()
        self.s1_store.cleanup()

    def __enter__(self) -> "StreamingRadixQuantileCalibrator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def apply_nonempty_triage(
    probs: np.ndarray,
    q_hat_0: float,
    q_hat_1: float,
    valid_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build non-empty 3-way triage Boolean masks ``({0} Safe, {0,1} Review, {1} Fire)``.

    Raw inclusion:
      ``raw_0 = (p_hat <= q_hat_0)``, ``raw_1 = (p_hat >= 1.0 - q_hat_1)``.
    Empty boundary routing:
      ``neither = (~raw_0) & (~raw_1)`` -> routed to ``{0, 1}`` (Review):
      ``in_0 = raw_0 | neither``, ``in_1 = raw_1 | neither``.
    """
    p64 = np.asarray(probs, dtype=np.float64)
    q0 = float(q_hat_0)
    q1 = float(q_hat_1)
    if not (0.0 <= q0 <= 1.0 and 0.0 <= q1 <= 1.0):
        raise ValueError(f"Quantiles must lie in [0, 1], got q_hat_0={q0}, q_hat_1={q1}")

    if valid_mask is None:
        v = np.ones(p64.shape, dtype=bool)
    else:
        v = np.asarray(valid_mask, dtype=bool)
        if v.shape != p64.shape:
            raise ValueError(f"valid_mask shape {v.shape} != probs shape {p64.shape}")

    if np.any(v):
        pv = p64[v]
        if not np.all(np.isfinite(pv)):
            raise ValueError("Non-finite probability values on valid pixels")
        if np.any((pv < 0.0) | (pv > 1.0)):
            raise ValueError("Probability values on valid pixels must lie in [0, 1]")

    raw_0 = (p64 <= q0) & v
    raw_1 = (p64 >= (1.0 - q1)) & v
    neither = (~raw_0) & (~raw_1) & v
    in_0 = (raw_0 | neither) & v
    in_1 = (raw_1 | neither) & v

    # Enforce empty_fraction == 0.0 on all valid pixels by invariant check.
    if bool(np.any((~in_0) & (~in_1) & v)):
        raise AssertionError("Non-empty triage invariant violated: found valid pixel in empty set")

    is_safe = in_0 & (~in_1) & v
    is_review = in_0 & in_1 & v
    is_fire = (~in_0) & in_1 & v
    set_size = (in_0.astype(np.uint8) + in_1.astype(np.uint8)) * v.astype(np.uint8)

    return {
        "valid_mask": v,
        "raw_0": raw_0,
        "raw_1": raw_1,
        "raw_empty": neither,
        "in_0": in_0,
        "in_1": in_1,
        "is_safe": is_safe,
        "is_review": is_review,
        "is_fire": is_fire,
        "set_size": set_size,
    }


@dataclass
class _UnitCounts:
    n_valid: int = 0
    n_fire: int = 0
    n_nonfire: int = 0
    covered_total: int = 0
    covered_fire: int = 0
    covered_nonfire: int = 0
    n_safe: int = 0
    n_review: int = 0
    n_fire_pred: int = 0
    n_raw_empty: int = 0
    n_empty: int = 0
    set_size_sum: int = 0
    n_bg_review: int = 0
    n_bg_fire_pred: int = 0

    def add(self, other: _UnitCounts) -> None:
        self.n_valid += other.n_valid
        self.n_fire += other.n_fire
        self.n_nonfire += other.n_nonfire
        self.covered_total += other.covered_total
        self.covered_fire += other.covered_fire
        self.covered_nonfire += other.covered_nonfire
        self.n_safe += other.n_safe
        self.n_review += other.n_review
        self.n_fire_pred += other.n_fire_pred
        self.n_raw_empty += other.n_raw_empty
        self.n_empty += other.n_empty
        self.set_size_sum += other.set_size_sum
        self.n_bg_review += other.n_bg_review
        self.n_bg_fire_pred += other.n_bg_fire_pred

    def to_metrics(self, *, has_labels: bool = True) -> dict[str, Any]:
        nv = self.n_valid
        if nv <= 0:
            return {
                "valid_pixels": 0,
                "fire_pixels": 0 if has_labels else None,
                "nonfire_pixels": 0 if has_labels else None,
                "empirical_coverage": None,
                "empirical_fire_coverage": None,
                "empirical_nonfire_coverage": None,
                "safe_fraction": None,
                "uncertain_fraction": None,
                "fire_fraction": None,
                "fire_or_review_fraction": None,
                "empty_fraction": 0.0,
                "raw_empty_rate": None,
                "mean_set_size": None,
                "bg_commission_rate": None,
                "bg_abstention_rate": None,
            }
        safe_frac = float(self.n_safe / nv)
        review_frac = float(self.n_review / nv)
        fire_frac = float(self.n_fire_pred / nv)
        empty_frac = float(self.n_empty / nv)
        raw_empty_frac = float(self.n_raw_empty / nv)
        mean_sz = float(self.set_size_sum / nv)
        if not has_labels:
            return {
                "valid_pixels": nv,
                "fire_pixels": None,
                "nonfire_pixels": None,
                "empirical_coverage": None,
                "empirical_fire_coverage": None,
                "empirical_nonfire_coverage": None,
                "safe_fraction": safe_frac,
                "uncertain_fraction": review_frac,
                "fire_fraction": fire_frac,
                "fire_or_review_fraction": float((self.n_fire_pred + self.n_review) / nv),
                "empty_fraction": empty_frac,
                "raw_empty_rate": raw_empty_frac,
                "mean_set_size": mean_sz,
                "bg_commission_rate": fire_frac,
                "bg_abstention_rate": review_frac,
            }
        return {
            "valid_pixels": nv,
            "fire_pixels": self.n_fire,
            "nonfire_pixels": self.n_nonfire,
            "empirical_coverage": float(self.covered_total / nv),
            "empirical_fire_coverage": float(self.covered_fire / self.n_fire) if self.n_fire > 0 else None,
            "empirical_nonfire_coverage": float(self.covered_nonfire / self.n_nonfire) if self.n_nonfire > 0 else None,
            "safe_fraction": safe_frac,
            "uncertain_fraction": review_frac,
            "fire_fraction": fire_frac,
            "fire_or_review_fraction": float((self.n_fire_pred + self.n_review) / nv),
            "empty_fraction": empty_frac,
            "raw_empty_rate": raw_empty_frac,
            "mean_set_size": mean_sz,
            "bg_commission_rate": float(self.n_bg_fire_pred / self.n_nonfire) if self.n_nonfire > 0 else None,
            "bg_abstention_rate": float(self.n_bg_review / self.n_nonfire) if self.n_nonfire > 0 else None,
        }


def _counts_from_triage(
    triage: dict[str, np.ndarray],
    y_true: np.ndarray | None,
) -> _UnitCounts:
    v = triage["valid_mask"]
    nv = int(np.count_nonzero(v))
    if nv == 0:
        return _UnitCounts()
    in_0 = triage["in_0"]
    in_1 = triage["in_1"]
    is_safe = triage["is_safe"]
    is_review = triage["is_review"]
    is_fire = triage["is_fire"]
    raw_empty = triage["raw_empty"]
    empty = (~in_0) & (~in_1) & v

    n_safe = int(np.count_nonzero(is_safe))
    n_review = int(np.count_nonzero(is_review))
    n_fire_pred = int(np.count_nonzero(is_fire))
    n_raw_empty = int(np.count_nonzero(raw_empty))
    n_empty = int(np.count_nonzero(empty))
    set_size_sum = int(np.sum(triage["set_size"][v], dtype=np.int64))

    if y_true is None:
        return _UnitCounts(
            n_valid=nv,
            n_safe=n_safe,
            n_review=n_review,
            n_fire_pred=n_fire_pred,
            n_raw_empty=n_raw_empty,
            n_empty=n_empty,
            set_size_sum=set_size_sum,
            n_bg_review=n_review,
            n_bg_fire_pred=n_fire_pred,
        )

    y_arr = np.asarray(y_true)
    if y_arr.shape != v.shape:
        raise ValueError(f"y_true shape {y_arr.shape} != valid_mask shape {v.shape}")
    gt_fire = (y_arr > 0) & v
    gt_bg = (~gt_fire) & v
    n_fire = int(np.count_nonzero(gt_fire))
    n_nonfire = nv - n_fire
    cov_fire = int(np.count_nonzero(gt_fire & in_1))
    cov_nonfire = int(np.count_nonzero(gt_bg & in_0))
    return _UnitCounts(
        n_valid=nv,
        n_fire=n_fire,
        n_nonfire=n_nonfire,
        covered_total=cov_fire + cov_nonfire,
        covered_fire=cov_fire,
        covered_nonfire=cov_nonfire,
        n_safe=n_safe,
        n_review=n_review,
        n_fire_pred=n_fire_pred,
        n_raw_empty=n_raw_empty,
        n_empty=n_empty,
        set_size_sum=set_size_sum,
        n_bg_review=int(np.count_nonzero(gt_bg & is_review)),
        n_bg_fire_pred=int(np.count_nonzero(gt_bg & is_fire)),
    )


class TriageEvaluationAccumulator:
    """Streaming accumulator for ``pixel_20m``, ``patch_256``, and ``cluster_scene_macro`` triage diagnostics."""

    def __init__(self, *, q_hat_0: float, q_hat_1: float, has_labels: bool = True) -> None:
        self.q_hat_0 = float(q_hat_0)
        self.q_hat_1 = float(q_hat_1)
        self.has_labels = bool(has_labels)
        self.pixel_counts = _UnitCounts()
        self.patch_metrics: list[dict[str, Any]] = []
        self.group_counts: dict[str, _UnitCounts] = {}
        self.patches_with_confident_fire = 0
        self.patches_with_review = 0
        self.patches_all_safe = 0

    def add_patch(
        self,
        *,
        patch_id: str,
        group_id: str,
        probs: np.ndarray,
        valid_mask: np.ndarray,
        y_true: np.ndarray | None = None,
    ) -> dict[str, Any]:
        triage = apply_nonempty_triage(probs, self.q_hat_0, self.q_hat_1, valid_mask=valid_mask)
        counts = _counts_from_triage(triage, y_true if self.has_labels else None)
        if counts.n_valid == 0:
            return {"patch_id": patch_id, "group_id": group_id, **counts.to_metrics(has_labels=self.has_labels)}

        self.pixel_counts.add(counts)
        if group_id not in self.group_counts:
            self.group_counts[group_id] = _UnitCounts()
        self.group_counts[group_id].add(counts)

        if counts.n_fire_pred > 0:
            self.patches_with_confident_fire += 1
        if counts.n_review > 0:
            self.patches_with_review += 1
        if counts.n_safe == counts.n_valid:
            self.patches_all_safe += 1

        pm = counts.to_metrics(has_labels=self.has_labels)
        pm["patch_id"] = patch_id
        pm["group_id"] = group_id
        self.patch_metrics.append(pm)
        return pm

    def summarize(self) -> dict[str, dict[str, Any]]:
        """Return empirical summaries for ``pixel_20m``, ``patch_256``, and ``cluster_scene_macro``."""
        n_vp = len(self.patch_metrics)
        patch_all_safe_rate = float(self.patches_all_safe / n_vp) if n_vp > 0 else 0.0
        patch_with_review_rate = float(self.patches_with_review / n_vp) if n_vp > 0 else 0.0
        patch_with_confident_fire_rate = float(self.patches_with_confident_fire / n_vp) if n_vp > 0 else 0.0

        pixel_summary = self.pixel_counts.to_metrics(has_labels=self.has_labels)
        pixel_summary["eval_unit"] = "pixel_20m"
        pixel_summary["coverage_claim"] = COVERAGE_CLAIM
        pixel_summary["n_valid_patches"] = n_vp
        pixel_summary["patches_with_confident_fire"] = self.patches_with_confident_fire
        pixel_summary["patches_with_review"] = self.patches_with_review
        pixel_summary["patches_all_safe"] = self.patches_all_safe
        pixel_summary["patch_all_safe_rate"] = patch_all_safe_rate
        pixel_summary["patch_with_review_rate"] = patch_with_review_rate
        pixel_summary["patch_with_confident_fire_rate"] = patch_with_confident_fire_rate

        patch_summary = _macro_aggregate_dicts(self.patch_metrics, eval_unit="patch_256", has_labels=self.has_labels)
        patch_summary["n_valid_patches"] = n_vp
        patch_summary["patches_with_confident_fire"] = self.patches_with_confident_fire
        patch_summary["patches_with_review"] = self.patches_with_review
        patch_summary["patches_all_safe"] = self.patches_all_safe
        patch_summary["patch_all_safe_rate"] = patch_all_safe_rate
        patch_summary["patch_with_review_rate"] = patch_with_review_rate
        patch_summary["patch_with_confident_fire_rate"] = patch_with_confident_fire_rate

        group_rows = [
            {"group_id": gid, **cnt.to_metrics(has_labels=self.has_labels)}
            for gid, cnt in sorted(self.group_counts.items())
        ]
        group_summary = _macro_aggregate_dicts(
            group_rows, eval_unit="cluster_scene_macro", has_labels=self.has_labels
        )
        group_summary["n_groups"] = len(group_rows)
        return {
            "pixel_20m": pixel_summary,
            "patch_256": patch_summary,
            "cluster_scene_macro": group_summary,
        }


def _macro_aggregate_dicts(
    rows: Sequence[Mapping[str, Any]],
    *,
    eval_unit: str,
    has_labels: bool,
) -> dict[str, Any]:
    keys = (
        "empirical_coverage",
        "empirical_fire_coverage",
        "empirical_nonfire_coverage",
        "safe_fraction",
        "uncertain_fraction",
        "fire_fraction",
        "fire_or_review_fraction",
        "empty_fraction",
        "raw_empty_rate",
        "mean_set_size",
        "bg_commission_rate",
        "bg_abstention_rate",
    )
    out: dict[str, Any] = {
        "eval_unit": eval_unit,
        "coverage_claim": COVERAGE_CLAIM,
        "valid_pixels": int(sum(int(r["valid_pixels"]) for r in rows)),
        "fire_pixels": int(sum(int(r["fire_pixels"]) for r in rows)) if has_labels else None,
        "nonfire_pixels": int(sum(int(r["nonfire_pixels"]) for r in rows)) if has_labels else None,
    }
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None and np.isfinite(float(r[k]))]
        out[k] = float(np.mean(vals)) if vals else None
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else None)
    if out["empty_fraction"] is None and rows:
        out["empty_fraction"] = 0.0
    return out


class CalFireAnalystReviewTriageAccumulator:
    """Evaluate conformal triage against CalFire 233-chip analyst review strictly at chip/component units.

    Never computes pixel-level human-ground-truth coverage from analyst review masks.
    """

    def __init__(self, *, q_hat_0: float, q_hat_1: float) -> None:
        self.q_hat_0 = float(q_hat_0)
        self.q_hat_1 = float(q_hat_1)
        self.n_chips = 0
        self.hand_pos_chips = 0
        self.hand_neg_chips = 0
        self.fire_pred_on_hand_pos = 0
        self.fire_pred_on_hand_neg = 0
        self.review_on_hand_pos = 0
        self.review_on_hand_neg = 0
        self.fire_or_review_on_hand_pos = 0
        self.fire_or_review_on_hand_neg = 0
        self.all_safe_on_hand_pos = 0
        self.all_safe_on_hand_neg = 0
        self.n_hand_components = 0
        self.n_fire_pred_components = 0
        self.n_fire_pred_matched = 0
        self.n_hand_matched_by_fire = 0
        self.n_for_components = 0
        self.n_for_matched = 0
        self.n_hand_matched_by_for = 0

    def add_chip(
        self,
        *,
        probs: np.ndarray,
        valid_mask: np.ndarray,
        hand_mask: np.ndarray,
    ) -> None:
        triage = apply_nonempty_triage(probs, self.q_hat_0, self.q_hat_1, valid_mask=valid_mask)
        hand_hw = np.asarray(hand_mask, dtype=bool)
        if hand_hw.shape != triage["valid_mask"].shape:
            raise ValueError("hand_mask shape mismatch")

        self.n_chips += 1
        hand_has = bool(np.any(hand_hw))
        pred_fire_hw = triage["is_fire"]
        pred_rev_hw = triage["is_review"]
        pred_for_hw = triage["in_1"]
        n_val = int(np.count_nonzero(triage["valid_mask"]))
        n_safe = int(np.count_nonzero(triage["is_safe"]))

        has_fire = bool(np.any(pred_fire_hw))
        has_rev = bool(np.any(pred_rev_hw))
        has_for = bool(np.any(pred_for_hw))
        all_safe = (n_val > 0) and (n_safe == n_val)

        if hand_has:
            self.hand_pos_chips += 1
            self.fire_pred_on_hand_pos += int(has_fire)
            self.review_on_hand_pos += int(has_rev)
            self.fire_or_review_on_hand_pos += int(has_for)
            self.all_safe_on_hand_pos += int(all_safe)
        else:
            self.hand_neg_chips += 1
            self.fire_pred_on_hand_neg += int(has_fire)
            self.review_on_hand_neg += int(has_rev)
            self.fire_or_review_on_hand_neg += int(has_for)
            self.all_safe_on_hand_neg += int(all_safe)

        if hand_has or has_for:
            h_lab, n_hand = ndimage_label(hand_hw, structure=STRUCT_8)
            self.n_hand_components += int(n_hand)

            if has_fire or hand_has:
                f_lab, n_f = ndimage_label(pred_fire_hw, structure=STRUCT_8)
                self.n_fire_pred_components += int(n_f)
                if n_f > 0 and n_hand > 0:
                    ov = (f_lab > 0) & (h_lab > 0)
                    if np.any(ov):
                        self.n_fire_pred_matched += int(np.unique(f_lab[ov]).size)
                        self.n_hand_matched_by_fire += int(np.unique(h_lab[ov]).size)

            u_lab, n_u = ndimage_label(pred_for_hw, structure=STRUCT_8)
            self.n_for_components += int(n_u)
            if n_u > 0 and n_hand > 0:
                ov_u = (u_lab > 0) & (h_lab > 0)
                if np.any(ov_u):
                    self.n_for_matched += int(np.unique(u_lab[ov_u]).size)
                    self.n_hand_matched_by_for += int(np.unique(h_lab[ov_u]).size)

    def summarize(self) -> dict[str, Any]:
        tp_fire = self.fire_pred_on_hand_pos
        fp_fire = self.fire_pred_on_hand_neg
        fn_fire = self.hand_pos_chips - tp_fire
        tn_fire = self.hand_neg_chips - fp_fire
        chip_fire_m = compute_binary_metrics_from_counts(tp_fire, fp_fire, fn_fire)

        tp_for = self.fire_or_review_on_hand_pos
        fp_for = self.fire_or_review_on_hand_neg
        fn_for = self.hand_pos_chips - tp_for
        tn_for = self.hand_neg_chips - fp_for
        chip_for_m = compute_binary_metrics_from_counts(tp_for, fp_for, fn_for)

        def _comp_f1(n_pred: int, n_pred_hit: int, n_hand: int, n_hand_hit: int) -> tuple[float, float, float]:
            prec = float(n_pred_hit / n_pred) if n_pred > 0 else (1.0 if n_hand == 0 else 0.0)
            rec = float(n_hand_hit / n_hand) if n_hand > 0 else 1.0
            f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
            return prec, rec, f1

        fp_c, fr_c, ff1_c = _comp_f1(
            self.n_fire_pred_components, self.n_fire_pred_matched, self.n_hand_components, self.n_hand_matched_by_fire
        )
        up_c, ur_c, uf1_c = _comp_f1(
            self.n_for_components, self.n_for_matched, self.n_hand_components, self.n_hand_matched_by_for
        )

        return {
            "assessment_unit": "analyst_review_chip_and_component_units_only",
            "pixel_human_gt_coverage_claimed": False,
            "n_reviewed_chips": self.n_chips,
            "hand_positive_chips": self.hand_pos_chips,
            "hand_negative_chips": self.hand_neg_chips,
            "confident_fire_chip_agreement": float((tp_fire + tn_fire) / self.n_chips) if self.n_chips else None,
            "confident_fire_chip_recall": float(chip_fire_m["recall"]),
            "confident_fire_chip_precision": float(chip_fire_m["precision"]),
            "confident_fire_chip_f1": float(chip_fire_m["f1"]),
            "confident_fire_chip_commission_rate": float(fp_fire / self.hand_neg_chips) if self.hand_neg_chips else None,
            "review_escalation_hand_pos_rate": float(self.review_on_hand_pos / self.hand_pos_chips) if self.hand_pos_chips else None,
            "review_escalation_hand_neg_rate": float(self.review_on_hand_neg / self.hand_neg_chips) if self.hand_neg_chips else None,
            "fire_or_review_chip_agreement": float((tp_for + tn_for) / self.n_chips) if self.n_chips else None,
            "fire_or_review_chip_recall": float(chip_for_m["recall"]),
            "fire_or_review_chip_f1": float(chip_for_m["f1"]),
            "all_safe_hand_neg_specificity": float(self.all_safe_on_hand_neg / self.hand_neg_chips) if self.hand_neg_chips else None,
            "n_hand_components": self.n_hand_components,
            "confident_fire_component_overlap_precision": fp_c,
            "confident_fire_component_overlap_recall": fr_c,
            "confident_fire_component_overlap_f1": ff1_c,
            "fire_or_review_component_overlap_precision": up_c,
            "fire_or_review_component_overlap_recall": ur_c,
            "fire_or_review_component_overlap_f1": uf1_c,
        }


def assert_calibration_isolation(
    *,
    cal_patch_ids: Sequence[str] | set[str],
    cal_tile_ids: Sequence[str] | set[str],
    cal_cluster_ids: Sequence[str] | set[str],
    outer_fold: int,
    manifest: Mapping[str, Any],
    seamlines_patch_ids: set[str] | None = None,
    calfire_patch_ids: set[str] | None = None,
    calfire_fires: set[str] | None = None,
) -> None:
    """Strictly verify calibration data has zero overlap with ``outer_test``, Seamlines, or CalFire."""
    cal_pids = {str(x) for x in cal_patch_ids}
    cal_tids = {str(x) for x in cal_tile_ids}
    cal_cids = {str(x) for x in cal_cluster_ids}

    test_clusters = {
        str(cid) for cid, f in manifest.get("cluster_to_fold", {}).items() if int(f) == int(outer_fold)
    }
    test_tiles = {
        str(tid) for tid, f in manifest.get("tile_to_fold", {}).items() if int(f) == int(outer_fold)
    }
    if cal_cids & test_clusters:
        raise ValueError(
            f"Outer-test cluster leakage into fold {outer_fold} calibration: {sorted(cal_cids & test_clusters)}"
        )
    if cal_tids & test_tiles:
        raise ValueError(
            f"Outer-test tile leakage into fold {outer_fold} calibration: {sorted(cal_tids & test_tiles)}"
        )
    if seamlines_patch_ids and (cal_pids & seamlines_patch_ids):
        raise ValueError("Seamlines patch leakage detected in calibration set")
    if calfire_patch_ids and (cal_pids & calfire_patch_ids):
        raise ValueError("CalFire chip leakage detected in calibration set")
    if calfire_fires and (cal_tids & calfire_fires):
        raise ValueError("CalFire fire-incident ID leakage detected in calibration set")


def audit_stage2_oof_parquet_for_conformal(
    *,
    oof_parquet_path: Path,
    outer_fold: int,
    expected_outer_train_valid_pixels: int,
    phase3_fold_provenance: Mapping[str, Any],
    m2_fold_provenance: Mapping[str, Any],
    manifest: Mapping[str, Any],
    model_keys: Sequence[str] = ("M4_lightgbm", "M4_xgboost"),
) -> dict[str, Any]:
    """Audit whether a saved ``stage2_oof_probs_fold{f}.parquet`` is suitable for Phase 5 calibration.

    Checks:
      1. Exact full valid-pixel population coverage (rejects sampled D-03 subsets).
      2. Zero held-out inner-cluster influence on Stage-2 tree count / threshold selection.
      3. Zero held-out inner-cluster influence on Stage-1 M2 checkpoint epoch selection.
      4. Zero outer_test tile/cluster contamination.
    """
    reasons: list[str] = []
    if not oof_parquet_path.is_file():
        return {
            "outer_fold": int(oof_parquet_path.stem.split("fold")[-1]) if "fold" in oof_parquet_path.stem else int(outer_fold),
            "suitable": False,
            "reasons": [f"missing_oof_parquet:{oof_parquet_path}"],
        }

    schema_names = pq.read_schema(oof_parquet_path).names
    cols_to_read = [c for c in ("patch_id", "tile_id", "cluster_id", "outer_fold", "inner_fold", "label", "stratum") if c in schema_names]
    df = pd.read_parquet(oof_parquet_path, columns=cols_to_read)
    n_rows = int(len(df))
    exp_px = int(expected_outer_train_valid_pixels)

    # Check 1: Outer-test isolation
    assert_calibration_isolation(
        cal_patch_ids=df["patch_id"].unique() if "patch_id" in df.columns else (),
        cal_tile_ids=df["tile_id"].unique() if "tile_id" in df.columns else (),
        cal_cluster_ids=df["cluster_id"].unique() if "cluster_id" in df.columns else (),
        outer_fold=outer_fold,
        manifest=manifest,
    )

    # Check 2: Full valid-pixel population coverage
    coverage_ratio = float(n_rows / exp_px) if exp_px > 0 else 0.0
    is_full_pop = n_rows == exp_px and exp_px > 0
    if not is_full_pop:
        strata_counts = df["stratum"].value_counts().to_dict() if "stratum" in df.columns else {}
        reasons.append(
            f"sampled_subset_only: {n_rows:,} rows vs {exp_px:,} valid outer_train pixels "
            f"({100.0 * coverage_ratio:.4f}%; strata={strata_counts})"
        )

    # Check 3: Held-out cluster influence on Stage-2 tree count (`tuned_n_trees`)
    stage2_model_issues: dict[str, str] = {}
    p3_models = phase3_fold_provenance.get("models", {})
    for mkey in model_keys:
        minfo = p3_models.get(mkey, {})
        wup = minfo.get("inner_warmup_best_iters")
        tuned_n = minfo.get("tuned_n_trees")
        nested_ok = bool(minfo.get("nested_oof_tree_count_isolation", False))
        if nested_ok:
            continue
        if not wup or tuned_n is None:
            stage2_model_issues[mkey] = "missing_inner_tree_count_provenance"
        else:
            stage2_model_issues[mkey] = (
                f"held_out_cluster_influenced_tuned_n_trees: shared tuned_n_trees={tuned_n} "
                f"was averaged from all 4 inner_warmup_best_iters={wup} (including held-out fold k)"
            )
    if stage2_model_issues:
        reasons.append(f"stage2_held_out_cluster_tree_count_influence: {stage2_model_issues}")

    # Check 4: Held-out cluster influence on Stage-1 M2 checkpoint (`best_epoch`)
    m2_nested_ok = bool(m2_fold_provenance.get("nested_val_checkpoint_isolation", False))
    m2_inner = m2_fold_provenance.get("inner_models", {})
    m2_epochs = {
        str(k): v.get("best_epoch")
        for k, v in sorted(m2_inner.items())
        if isinstance(v, dict)
    }
    m2_total_epochs = {
        str(k): v.get("epochs")
        for k, v in sorted(m2_inner.items())
        if isinstance(v, dict)
    }
    if not m2_nested_ok:
        reasons.append(
            f"stage1_m2_held_out_cluster_best_epoch_selection: inner_models selected best_epoch={m2_epochs} "
            f"(out of {m2_total_epochs} epochs) by validating on held-out inner_fold==k"
        )

    return {
        "outer_fold": int(outer_fold),
        "oof_parquet_path": str(oof_parquet_path),
        "n_rows": n_rows,
        "expected_outer_train_valid_pixels": exp_px,
        "population_coverage_fraction": coverage_ratio,
        "is_full_valid_pixel_population": is_full_pop,
        "stage2_model_issues": stage2_model_issues,
        "m2_inner_best_epochs": m2_epochs,
        "suitable": len(reasons) == 0,
        "reasons": reasons,
    }


def audit_checkout_calibration_suitability(
    root: Path = REPO_ROOT,
    *,
    cfg_m5: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Verify whether the current repository state supports valid full-population M5a calibration.

    Checks saved ``stage2_oof_probs_fold*.parquet`` suitability AND checks whether clean,
    full-population M2 ``dl_spatial`` features / reproducible M2 checkpoints exist on disk.
    """
    if cfg_m5 is None:
        cfg_m5 = load_config(root / "configs" / "m5_uq_xai.yaml", root / "configs" / "base.yaml")
    manifest_id = str(cfg_m5["splits"]["split_manifest_id"])
    tables_dir = resolve_repo_path(cfg_m5["paths"]["tables_dir"], repo_root=root)
    preds_dir = resolve_repo_path(cfg_m5["paths"]["predictions_dir"], repo_root=root)
    ckpt_dir = resolve_repo_path(cfg_m5["paths"]["checkpoints_dir"], repo_root=root)
    features_dir = resolve_repo_path(cfg_m5["paths"]["features_dir"], repo_root=root)
    resolved_db = db_path or resolve_repo_path(cfg_m5["paths"]["registry_db"], repo_root=root)

    manifest = json.loads((tables_dir / f"split_manifest_{manifest_id}.json").read_text(encoding="utf-8"))
    m2_prov = json.loads((tables_dir / "m2_oof_provenance.json").read_text(encoding="utf-8"))

    conn = connect_registry(resolved_db)
    try:
        reg_audit = audit_registry(conn, repo_root=root, require_empty_normalization_stats=False)
        outer_train_valid_by_fold = {
            f: int(
                conn.execute(
                    "SELECT SUM(valid_pixels) FROM patches WHERE dataset = 'fusioka_s2' AND outer_fold != ?;",
                    (f,),
                ).fetchone()[0]
            )
            for f in range(5)
        }
    finally:
        conn.close()

    fold_audits: dict[str, Any] = {}
    m2_pth_files = sorted(str(p.relative_to(root)) for p in ckpt_dir.rglob("*.pth")) if ckpt_dir.is_dir() else []
    m2_outer_train_handoffs = (
        sorted(str(p.relative_to(root)) for p in (features_dir / "m2_handoff").glob("outer_train_*"))
        if (features_dir / "m2_handoff").is_dir()
        else []
    )

    for f in range(5):
        p3_fold = json.loads((tables_dir / f"phase3_fold{f}_provenance.json").read_text(encoding="utf-8"))
        m2_fold = m2_prov["folds"][str(f)]
        oof_pq = preds_dir / f"stage2_oof_probs_fold{f}.parquet"
        fa = audit_stage2_oof_parquet_for_conformal(
            oof_parquet_path=oof_pq,
            outer_fold=f,
            expected_outer_train_valid_pixels=outer_train_valid_by_fold[f],
            phase3_fold_provenance=p3_fold,
            m2_fold_provenance=m2_fold,
            manifest=manifest,
        )
        m2_oof_pq = preds_dir / f"m2_oof_dl_spatial_fold{f}.parquet"
        m2_oof_rows = int(pq.read_metadata(m2_oof_pq).num_rows) if m2_oof_pq.is_file() else 0
        fa["m2_oof_dl_spatial_rows"] = m2_oof_rows
        fa["m2_oof_covers_full_population"] = m2_oof_rows == outer_train_valid_by_fold[f]
        fold_audits[str(f)] = fa

    all_saved_suitable = all(fa["suitable"] for fa in fold_audits.values())
    all_m2_full_pop = all(fa["m2_oof_covers_full_population"] for fa in fold_audits.values())
    has_m2_ckpts = len(m2_pth_files) == 20

    recalibration_blockers: list[str] = []
    if not all_saved_suitable:
        if not all_m2_full_pop and not m2_outer_train_handoffs:
            recalibration_blockers.append(
                "Stage-1 M2 full-population outer_train dl_spatial features are absent on disk "
                "(outputs/predictions/m2_oof_dl_spatial_fold*.parquet stores only the ~0.05% D-03 sampled subset; "
                "data/features/m2_handoff/ stores only outer_test, seamlines, and calfire_test)."
            )
        if not has_m2_ckpts:
            recalibration_blockers.append(
                f"All 20 Phase 2 Stage-1 M2 inner-fold .pth checkpoints were deleted after Phase 2 "
                f"(found {len(m2_pth_files)} .pth files under outputs/checkpoints/)."
            )
        recalibration_blockers.append(
            "Deleted Phase 2 M2 inner checkpoints cannot be bitwise reproduced (src/models/m2_unet.py ran "
            "fp16 CUDA AMP without cudnn.deterministic/use_deterministic_algorithms), and Phase 2 M2 itself "
            "selected best_epoch on held-out inner_fold==k. Retraining M2 cleanly without calibration-cluster "
            "influence would yield different Stage-1 M2 models incompatible with existing Phase 3 M4 checkpoints "
            "and existing Phase 2-4 m2_handoff evaluation archives."
        )

    can_proceed = all_saved_suitable
    return {
        "checked_at": utc_now_iso(),
        "split_manifest_id": manifest_id,
        "registry_audit": reg_audit,
        "saved_stage2_oof_suitable": all_saved_suitable,
        "m2_pth_checkpoints_found": len(m2_pth_files),
        "m2_outer_train_full_handoffs_found": len(m2_outer_train_handoffs),
        "can_proceed": can_proceed,
        "recalibration_blockers": recalibration_blockers,
        "folds": fold_audits,
    }


def _build_conformal_audit_rows(
    *,
    run_id: str,
    model_name: str,
    outer_fold: int,
    cal_mode: str,
    alpha: float,
    q_hat_0: float,
    q_hat_1: float,
    eval_summaries: Mapping[str, Mapping[str, Any]],
    seamline_uncertain_fraction: float | None,
    calfire_uncertain_fraction: float | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for unit in EVAL_UNITS:
        m = eval_summaries[unit]
        if float(m["empty_fraction"]) != 0.0:
            raise AssertionError(f"Non-empty invariant violated on {run_id} {cal_mode} {alpha} {unit}")
        rows.append(
            {
                "audit_id": f"{run_id}_{cal_mode}_a{int(round(alpha * 100)):02d}_{unit}",
                "run_id": run_id,
                "cal_mode": cal_mode,
                "eval_unit": unit,
                "alpha": float(alpha),
                "q_hat_0": float(q_hat_0),
                "q_hat_1": float(q_hat_1),
                "empirical_coverage": m.get("empirical_coverage"),
                "empirical_fire_coverage": m.get("empirical_fire_coverage"),
                "empirical_nonfire_coverage": m.get("empirical_nonfire_coverage"),
                "uncertain_fraction": m.get("uncertain_fraction"),
                "empty_fraction": 0.0,
                "raw_empty_rate": m.get("raw_empty_rate"),
                "seamline_uncertain_fraction": seamline_uncertain_fraction,
                "calfire_uncertain_fraction": calfire_uncertain_fraction,
                "coverage_claim": COVERAGE_CLAIM,
                "model_name": model_name,
                "outer_fold": int(outer_fold),
            }
        )
    return rows


def run_phase5_from_clean_predictors(
    *,
    fold_inputs: Sequence[Mapping[str, Any]],
    cfg_m5: dict[str, Any],
    repo_root: Path,
    db_path: Path,
    config_hash: str,
    seed: int,
    hardware_profile: str,
    split_manifest_id: str,
    metric_contract_version: str = METRIC_CONTRACT_VERSION,
) -> dict[str, Any]:
    """Execute Phase 5 M5a calibration and evaluation given verified leak-free full-population inputs.

    Each element of ``fold_inputs`` must supply, for one ``(outer_fold, model_name)``:
      - ``outer_fold`` (int), ``model_name`` (str), ``threshold`` (float | None),
      - ``cal_y``, ``cal_probs``, ``cal_patch_ids``, ``cal_tile_ids``, ``cal_cluster_ids``,
      - ``manifest`` (dict), ``expected_outer_train_valid_pixels`` (int),
      - ``outer_test_patches`` (iterable of ``(patch_id, cluster_id, probs, valid_mask, y_true)``),
      - optional ``seamlines_patches`` (iterable of ``(patch_id, tile_id, probs, valid_mask)``),
      - optional ``calfire_rule_patches`` (iterable of ``(patch_id, fire, probs, valid_mask, rule_mask)``),
      - optional ``calfire_review_chips`` (iterable of ``(patch_id, fire, probs, valid_mask, hand_mask)``),
      - ``baseline_micro_f1`` (float), ``baseline_scene_macro_f1`` (float).
    """
    alphas = [float(a) for a in cfg_m5["conformal"]["alphas"]]
    cal_modes = [str(m) for m in cfg_m5["conformal"]["primary_cal_modes"]]
    if set(alphas) != {0.05, 0.10}:
        raise ValueError(f"Expected alphas [0.05, 0.10], got {alphas}")
    if tuple(cal_modes) != CALIBRATION_MODES:
        raise ValueError(f"Expected primary_cal_modes {CALIBRATION_MODES}, got {cal_modes}")

    tables_dir = resolve_repo_path(cfg_m5["paths"]["tables_dir"], repo_root=repo_root)
    tables_dir.mkdir(parents=True, exist_ok=True)
    fold_csv_rel = "outputs/tables/phase5_m5a_fold_metrics.csv"
    fold_csv_path = resolve_repo_path(fold_csv_rel, repo_root=repo_root)
    seam_csv_path = tables_dir / "phase5_m5a_seamlines_metrics.csv"
    cf_rule_csv_path = tables_dir / "phase5_m5a_calfire_rule_mask_metrics.csv"
    cf_rev_csv_path = tables_dir / "phase5_m5a_calfire_analyst_review_metrics.csv"

    fusioka_rows: list[dict[str, Any]] = []
    seamlines_rows: list[dict[str, Any]] = []
    cf_rule_rows: list[dict[str, Any]] = []
    cf_rev_rows: list[dict[str, Any]] = []
    audit_db_rows: list[dict[str, Any]] = []
    run_db_rows: list[dict[str, Any]] = []

    for item in fold_inputs:
        outer_fold = int(item["outer_fold"])
        model_name = str(item["model_name"])
        manifest = item["manifest"]
        cal_y = np.asarray(item["cal_y"], dtype=np.uint8)
        cal_probs = np.asarray(item["cal_probs"], dtype=np.float64)
        exp_px = int(item["expected_outer_train_valid_pixels"])
        if int(cal_y.size) != exp_px:
            raise CalibrationBlockedError(
                f"Calibration array size {cal_y.size} != expected full valid-pixel count {exp_px} on fold {outer_fold}",
                {"outer_fold": outer_fold, "n_cal": int(cal_y.size), "expected_outer_train_valid_pixels": exp_px},
            )
        if not bool(item.get("calibration_is_leak_free", False)):
            raise CalibrationBlockedError(
                f"Calibration data for fold {outer_fold} / {model_name} is not marked leak-free",
                {"outer_fold": outer_fold, "model_name": model_name},
            )

        assert_calibration_isolation(
            cal_patch_ids=item["cal_patch_ids"],
            cal_tile_ids=item["cal_tile_ids"],
            cal_cluster_ids=item["cal_cluster_ids"],
            outer_fold=outer_fold,
            manifest=manifest,
            seamlines_patch_ids=item.get("seamlines_patch_ids"),
            calfire_patch_ids=item.get("calfire_patch_ids"),
            calfire_fires=item.get("calfire_fires"),
        )

        run_id = f"m5a_{model_name}_fold{outer_fold}_{config_hash[:8]}"
        run_db_rows.append(
            {
                "run_id": run_id,
                "model_stage": "M5",
                "model_name": f"m5a_{model_name}",
                "outer_fold": outer_fold,
                "status": "completed",
                "config_hash": config_hash,
                "seed": seed,
                "hardware_profile": hardware_profile,
                "split_manifest_id": split_manifest_id,
                "metric_contract_version": metric_contract_version,
                "threshold": item.get("threshold"),
                "threshold_selection_method": "inner_cluster_cross_conformal_nonempty",
                "tuning_split": "outer_train",
                "micro_f1": float(item["baseline_micro_f1"]),
                "scene_macro_f1": float(item["baseline_scene_macro_f1"]),
                "artifact_path": fold_csv_rel,
            }
        )

        cal_source = str(
            item.get(
                "cal_prediction_source",
                "nested_inner_cluster_oof_single_heldout_model_full_valid_outer_train",
            )
        )
        eval_source = str(
            item.get(
                "eval_prediction_source",
                "m4_refit_on_outer_train_with_4model_m2_ensemble_handoff",
            )
        )
        mismatch_note = str(
            item.get(
                "prediction_source_mismatch_note",
                "Calibration predictions come from held-out inner-fold models while outer_test/OOD "
                "evaluation predictions come from full outer_train M4 using 4-model M2 ensemble logits; "
                "scores are not assumed exchangeable.",
            )
        )

        for cal_mode in cal_modes:
            for alpha in alphas:
                q_info = calibrate_conformal_quantiles(cal_y, cal_probs, alpha=alpha, cal_mode=cal_mode)
                q0 = q_info["q_hat_0"]
                q1 = q_info["q_hat_1"]

                acc_test = TriageEvaluationAccumulator(q_hat_0=q0, q_hat_1=q1, has_labels=True)
                for pid, cid, p_hw, v_hw, y_hw in item["outer_test_patches"]:
                    acc_test.add_patch(patch_id=pid, group_id=cid, probs=p_hw, valid_mask=v_hw, y_true=y_hw)
                test_sums = acc_test.summarize()

                common_prov = {
                    "config_hash": config_hash,
                    "split_manifest_id": split_manifest_id,
                    "metric_contract_version": metric_contract_version,
                    "cal_prediction_source": cal_source,
                    "eval_prediction_source": eval_source,
                    "prediction_source_mismatch_disclosed": True,
                    "prediction_source_mismatch_note": mismatch_note,
                }

                sl_uncertain: float | None = None
                if item.get("seamlines_patches") is not None:
                    acc_sl = TriageEvaluationAccumulator(q_hat_0=q0, q_hat_1=q1, has_labels=False)
                    for pid, tid, p_hw, v_hw in item["seamlines_patches"]:
                        acc_sl.add_patch(patch_id=pid, group_id=tid, probs=p_hw, valid_mask=v_hw, y_true=None)
                    sl_sums = acc_sl.summarize()
                    sl_uncertain = sl_sums["pixel_20m"]["uncertain_fraction"]
                    for u_name, u_m in sl_sums.items():
                        seamlines_rows.append(
                            {
                                "dataset": "fusioka_seamlines",
                                "has_human_ground_truth": False,
                                "model_name": model_name,
                                "outer_fold": outer_fold,
                                "cal_mode": cal_mode,
                                "alpha": alpha,
                                "q_hat_0": q0,
                                "q_hat_1": q1,
                                **common_prov,
                                **u_m,
                            }
                        )

                cf_uncertain: float | None = None
                if item.get("calfire_rule_patches") is not None:
                    acc_cf = TriageEvaluationAccumulator(q_hat_0=q0, q_hat_1=q1, has_labels=True)
                    for pid, fire, p_hw, v_hw, r_hw in item["calfire_rule_patches"]:
                        acc_cf.add_patch(patch_id=pid, group_id=fire, probs=p_hw, valid_mask=v_hw, y_true=r_hw)
                    cf_sums = acc_cf.summarize()
                    cf_uncertain = cf_sums["pixel_20m"]["uncertain_fraction"]
                    for u_name, u_m in cf_sums.items():
                        cf_rule_rows.append(
                            {
                                "dataset": "calfire_s2_25fires",
                                "assessment_type": "swir_rule_mask_agreement_not_human_gt",
                                "model_name": model_name,
                                "outer_fold": outer_fold,
                                "cal_mode": cal_mode,
                                "alpha": alpha,
                                "q_hat_0": q0,
                                "q_hat_1": q1,
                                **common_prov,
                                **u_m,
                            }
                        )

                if item.get("calfire_review_chips") is not None:
                    acc_rev = CalFireAnalystReviewTriageAccumulator(q_hat_0=q0, q_hat_1=q1)
                    for pid, fire, p_hw, v_hw, h_hw in item["calfire_review_chips"]:
                        acc_rev.add_chip(probs=p_hw, valid_mask=v_hw, hand_mask=h_hw)
                    rev_sum = acc_rev.summarize()
                    cf_rev_rows.append(
                        {
                            "dataset": "calfire_s2_25fires",
                            "model_name": model_name,
                            "outer_fold": outer_fold,
                            "cal_mode": cal_mode,
                            "alpha": alpha,
                            "q_hat_0": q0,
                            "q_hat_1": q1,
                            **common_prov,
                            **rev_sum,
                        }
                    )

                for u_name, u_m in test_sums.items():
                    fusioka_rows.append(
                        {
                            "run_id": run_id,
                            "model_name": model_name,
                            "outer_fold": outer_fold,
                            "cal_mode": cal_mode,
                            "alpha": alpha,
                            "q_hat_0": q0,
                            "q_hat_1": q1,
                            "n_cal_total": q_info["n_cal_total"],
                            "n_cal_fire": q_info["n_cal_fire"],
                            "n_cal_nonfire": q_info["n_cal_nonfire"],
                            **common_prov,
                            **u_m,
                        }
                    )

                audit_db_rows.extend(
                    _build_conformal_audit_rows(
                        run_id=run_id,
                        model_name=model_name,
                        outer_fold=outer_fold,
                        cal_mode=cal_mode,
                        alpha=alpha,
                        q_hat_0=q0,
                        q_hat_1=q1,
                        eval_summaries=test_sums,
                        seamline_uncertain_fraction=sl_uncertain,
                        calfire_uncertain_fraction=cf_uncertain,
                    )
                )

    pd.DataFrame(fusioka_rows).to_csv(fold_csv_path, index=False)
    if seamlines_rows:
        pd.DataFrame(seamlines_rows).to_csv(seam_csv_path, index=False)
    if cf_rule_rows:
        pd.DataFrame(cf_rule_rows).to_csv(cf_rule_csv_path, index=False)
    if cf_rev_rows:
        pd.DataFrame(cf_rev_rows).to_csv(cf_rev_csv_path, index=False)

    conn = init_registry(db_path)
    try:
        for r in run_db_rows:
            upsert_experiment_run(conn, r)
        for a in audit_db_rows:
            insert_conformal_audit(conn, a)
        reg_audit = audit_registry(conn, repo_root=repo_root, require_empty_normalization_stats=False)
    finally:
        conn.close()

    return {
        "fold_metrics_csv": str(fold_csv_path),
        "seamlines_csv": str(seam_csv_path) if seamlines_rows else None,
        "calfire_rule_csv": str(cf_rule_csv_path) if cf_rule_rows else None,
        "calfire_review_csv": str(cf_rev_csv_path) if cf_rev_rows else None,
        "n_conformal_audit_rows": len(audit_db_rows),
        "registry_audit": reg_audit,
    }


CLEAN_REBUILD_SUBDIR = "m5_clean_v2"
CLEAN_RUN_TAG = "nested_v2"


def _sha256_file_conformal(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_csv(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)


def _atomic_write_json(payload: Any, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, out_path)


def audit_clean_nested_provenance(
    root: Path = REPO_ROOT,
    *,
    cfg_m2: dict[str, Any] | None = None,
    cfg_m4: dict[str, Any] | None = None,
    cfg_m5: dict[str, Any] | None = None,
    db_path: Path | None = None,
    expected_epochs: int | None = None,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    rebuild_subdir: str = CLEAN_REBUILD_SUBDIR,
) -> dict[str, Any]:
    """Verify full-population, zero-leakage provenance for clean nested Stage-1/Stage-2 Phase 5 artifacts."""
    root = Path(root)
    if cfg_m2 is None:
        cfg_m2 = load_config(root / "configs" / "m2_unet.yaml", root / "configs" / "base.yaml")
    if cfg_m4 is None:
        cfg_m4 = load_config(root / "configs" / "m4_hybrid.yaml", root / "configs" / "base.yaml")
    if cfg_m5 is None:
        cfg_m5 = load_config(root / "configs" / "m5_uq_xai.yaml", root / "configs" / "base.yaml")

    tables_dir = resolve_repo_path(cfg_m5["paths"]["tables_dir"], repo_root=root)
    rebuild_dir = tables_dir / rebuild_subdir
    manifest_id = str(cfg_m5["splits"]["split_manifest_id"])
    manifest_path = tables_dir / f"split_manifest_{manifest_id}.json"
    if db_path is None:
        db_path = resolve_repo_path(cfg_m5["paths"]["registry_db"], repo_root=root)

    blockers: list[str] = []
    if not manifest_path.is_file():
        return {
            "checked_at": utc_now_iso(),
            "can_proceed": False,
            "rebuild_dir": str(rebuild_dir),
            "blockers": [f"Missing split manifest: {manifest_path}"],
            "folds": {},
        }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    conn = connect_registry(db_path)
    try:
        reg_audit = audit_registry(conn, repo_root=root, require_empty_normalization_stats=False)
        fold_valid_rows = conn.execute(
            """
            SELECT outer_fold, SUM(valid_pixels) AS valid_px, SUM(fire_pixels) AS fire_px
            FROM patches
            WHERE dataset = 'fusioka_s2'
            GROUP BY outer_fold;
            """
        ).fetchall()
        sl_patch_ids = {
            str(r["patch_id"])
            for r in conn.execute("SELECT patch_id FROM patches WHERE dataset = 'fusioka_seamlines';").fetchall()
        }
        cf_patch_ids = {
            str(r["patch_id"])
            for r in conn.execute("SELECT patch_id FROM patches WHERE dataset = 'calfire';").fetchall()
        }
    finally:
        conn.close()

    total_valid = sum(int(r["valid_px"]) for r in fold_valid_rows)
    valid_by_fold = {int(r["outer_fold"]): int(r["valid_px"]) for r in fold_valid_rows}
    expected_outer_train_px = {f: total_valid - valid_by_fold.get(f, 0) for f in range(5)}

    exp_m2_hash = compute_config_hash(cfg_m2)
    exp_m4_hash = compute_config_hash(cfg_m4)
    exp_m5_hash = compute_config_hash(cfg_m5)
    exp_ep = int(expected_epochs) if expected_epochs is not None else int(cfg_m2["training"]["epochs"])

    norm_path = rebuild_dir / "nested_normalization_provenance.json"
    if not norm_path.is_file():
        blockers.append(f"Missing nested normalization provenance: {norm_path}")
    else:
        norm_meta = json.loads(norm_path.read_text(encoding="utf-8"))
        if str(norm_meta.get("split_manifest_id", "")) != manifest_id:
            blockers.append("nested_normalization_provenance split_manifest_id mismatch")
        if not bool(norm_meta.get("strict_exclusion_verified", False)):
            blockers.append("nested_normalization_provenance failed strict exclusion check")
        norm_folds = norm_meta.get("folds", {})
        c2f = manifest.get("cluster_to_fold", {})
        for f in folds:
            f_int = int(f)
            f_norm = norm_folds.get(str(f_int))
            if not isinstance(f_norm, dict):
                continue
            outer_test_cids = {str(c) for c, of in c2f.items() if int(of) == f_int}
            for subset_key, expected_excl_inner, entry in (
                [("full_outer_train", [], f_norm.get("full_outer_train"))]
                + [
                    (f"leave_one_{k}", [int(k)], v)
                    for k, v in dict(f_norm.get("leave_one_inner", {})).items()
                ]
                + [
                    (f"leave_two_{k}", sorted(int(p) for p in k.split("_")), v)
                    for k, v in dict(f_norm.get("leave_two_inner", {})).items()
                ]
            ):
                if not isinstance(entry, dict):
                    blockers.append(f"nested_normalization_provenance missing {subset_key} for fold {f_int}")
                    continue
                if sorted(int(x) for x in entry.get("excluded_inner_folds", [])) != expected_excl_inner:
                    blockers.append(
                        f"nested_normalization_provenance excluded_inner_folds mismatch on fold {f_int} {subset_key}"
                    )
                incl_c = {str(c) for c in entry.get("included_clusters", [])}
                excl_c = {str(c) for c in entry.get("excluded_clusters", [])}
                if incl_c & outer_test_cids or incl_c & excl_c:
                    blockers.append(f"nested_normalization_provenance cluster leakage on fold {f_int} {subset_key}")

    fold_audits: dict[str, dict[str, Any]] = {}
    all_folds_ok = len(blockers) == 0
    for f in folds:
        f_int = int(f)
        comp_path = rebuild_dir / f"fold{f_int}_complete.json"
        m5a_path = rebuild_dir / f"fold{f_int}_m5a_results.json"
        p234_path = rebuild_dir / f"fold{f_int}_phase234_metrics.json"
        reasons: list[str] = []

        if not comp_path.is_file():
            reasons.append(f"missing:{comp_path.name}")
        if not m5a_path.is_file():
            reasons.append(f"missing:{m5a_path.name}")
        if not p234_path.is_file():
            reasons.append(f"missing:{p234_path.name}")

        if not reasons:
            comp = json.loads(comp_path.read_text(encoding="utf-8"))
            m5a = json.loads(m5a_path.read_text(encoding="utf-8"))

            if str(comp.get("split_manifest_id", "")) != manifest_id:
                reasons.append("split_manifest_id_mismatch")
            if str(comp.get("cfg_m2_hash", "")) != exp_m2_hash:
                reasons.append("cfg_m2_hash_mismatch")
            if str(comp.get("cfg_m4_hash", "")) != exp_m4_hash:
                reasons.append("cfg_m4_hash_mismatch")
            if str(comp.get("cfg_m5_hash", "")) != exp_m5_hash:
                reasons.append("cfg_m5_hash_mismatch")

            for req_flag in (
                "nested_val_checkpoint_isolation",
                "fixed_epoch_no_val_leakage",
                "discrete_d4_only",
                "nested_oof_tree_count_isolation",
                "d03_sampling_isolated",
                "zero_outer_test_leakage",
                "zero_seamlines_leakage",
                "zero_calfire_leakage",
            ):
                if not bool(comp.get(req_flag, False)):
                    reasons.append(f"flag_false:{req_flag}")

            if int(comp.get("stage1_epochs", -1)) != exp_ep:
                reasons.append(f"epochs_mismatch:{comp.get('stage1_epochs')}!={exp_ep}")

            exp_px = int(expected_outer_train_px[f_int])
            got_px = int(comp.get("cal_population_pixels", -1))
            if got_px != exp_px or exp_px <= 0:
                reasons.append(f"population_mismatch:{got_px}!={exp_px}")

            # Verify calibration cluster/tile lists recorded in completion provenance never intersect outer_test/external
            cal_clusters = comp.get("cal_cluster_ids", [])
            cal_tiles = comp.get("cal_tile_ids", [])
            if not cal_clusters or not cal_tiles:
                reasons.append("missing_cal_cluster_or_tile_ids")
            else:
                try:
                    assert_calibration_isolation(
                        cal_patch_ids=comp.get("cal_sample_patch_ids", []),
                        cal_tile_ids=cal_tiles,
                        cal_cluster_ids=cal_clusters,
                        outer_fold=f_int,
                        manifest=manifest,
                        seamlines_patch_ids=sl_patch_ids,
                        calfire_patch_ids=cf_patch_ids,
                    )
                except ValueError as exc:
                    reasons.append(f"isolation_error:{exc}")

            # Verify nested tree counts & checkpoints exist with matching sha256
            nested_cal = comp.get("nested_cal_models", {})
            for req_k in range(4):
                k_meta = nested_cal.get(str(req_k))
                if not isinstance(k_meta, dict):
                    reasons.append(f"missing_nested_cal_model_meta:cal_group_{req_k}")
                    continue
                d03_meta = k_meta.get("d03_sampling", {})
                if not isinstance(d03_meta, dict) or int(d03_meta.get("n_pos", 0)) <= 0 or "sampling_seed" not in d03_meta:
                    reasons.append(f"invalid_d03_sampling_meta:cal_group_{req_k}")
                expected_tuned_on = sorted({0, 1, 2, 3} - {req_k})
                libs_meta = k_meta.get("libs", {})
                for lib_name in ("lightgbm", "xgboost"):
                    lib_info = libs_meta.get(lib_name, {})
                    tuned_on = sorted(int(x) for x in lib_info.get("inner_folds_tuned_on", []))
                    if req_k in tuned_on or tuned_on != expected_tuned_on:
                        reasons.append(f"nested_tree_tuning_leakage:cal_group_{req_k}:{lib_name}:{tuned_on}")

            artifacts = comp.get("artifacts", [])
            if not artifacts:
                reasons.append("missing_artifact_checksums")
            for art in artifacts:
                ap = resolve_repo_path(art["path"], repo_root=root)
                if not ap.is_file():
                    reasons.append(f"missing_artifact:{art['path']}")
                elif _sha256_file_conformal(ap) != str(art["sha256"]):
                    reasons.append(f"sha256_mismatch:{art['path']}")

            # Verify temporary calibration scratch was cleaned up
            tmp_dir = resolve_repo_path(f"data/features/{rebuild_subdir}/_tmp_fold{f_int}", repo_root=root)
            if tmp_dir.exists() and any(tmp_dir.iterdir()):
                reasons.append(f"uncleaned_tmp_dir:{tmp_dir}")

            # Verify M5a metrics completeness and invariants
            f_rows = m5a.get("fusioka_rows", [])
            sl_rows = m5a.get("seamlines_rows", [])
            cfr_rows = m5a.get("calfire_rule_rows", [])
            cfv_rows = m5a.get("calfire_review_rows", [])
            exp_m5_rows = len(M4_MODEL_SPECS) * len(CALIBRATION_MODES) * 2 * len(EVAL_UNITS)
            if len(f_rows) != exp_m5_rows:
                reasons.append(f"fusioka_row_count:{len(f_rows)}!={exp_m5_rows}")
            if len(sl_rows) != exp_m5_rows:
                reasons.append(f"seamlines_row_count:{len(sl_rows)}!={exp_m5_rows}")
            if len(cfr_rows) != exp_m5_rows:
                reasons.append(f"calfire_rule_row_count:{len(cfr_rows)}!={exp_m5_rows}")
            if len(cfv_rows) != len(M4_MODEL_SPECS) * len(CALIBRATION_MODES) * 2:
                reasons.append(f"calfire_review_row_count:{len(cfv_rows)}")

            for r in f_rows:
                if int(r.get("n_cal_total", -1)) != exp_px:
                    reasons.append(f"row_n_cal_total_mismatch:{r.get('n_cal_total')}!={exp_px}")
                    break
                if float(r.get("empty_fraction", -1.0)) != 0.0:
                    reasons.append("empty_fraction_nonzero")
                    break
                if str(r.get("coverage_claim", "")) != COVERAGE_CLAIM:
                    reasons.append("invalid_coverage_claim")
                    break
            for r in sl_rows + cfr_rows:
                if float(r.get("empty_fraction", -1.0)) != 0.0:
                    reasons.append("external_empty_fraction_nonzero")
                    break

        fold_ok = len(reasons) == 0
        if not fold_ok:
            all_folds_ok = False
        fold_audits[str(f_int)] = {
            "outer_fold": f_int,
            "expected_outer_train_valid_pixels": int(expected_outer_train_px[f_int]),
            "suitable": fold_ok,
            "reasons": reasons,
        }

    return {
        "checked_at": utc_now_iso(),
        "split_manifest_id": manifest_id,
        "rebuild_dir": str(rebuild_dir),
        "registry_audit": reg_audit,
        "can_proceed": bool(all_folds_ok and not blockers),
        "blockers": blockers,
        "folds": fold_audits,
    }


def _summarize_grouped_means(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
    *,
    extra_const: dict[str, Any] | None = None,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for keys, sub in df.groupby(list(group_cols), dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        row["n_folds"] = int(len(sub))
        for mc in metric_cols:
            if mc not in sub.columns:
                continue
            vals = pd.to_numeric(sub[mc], errors="coerce").dropna().to_numpy(dtype=np.float64)
            row[f"{mc}_mean"] = float(np.mean(vals)) if vals.size > 0 else None
            row[f"{mc}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else (0.0 if vals.size == 1 else None)
        if extra_const:
            row.update(extra_const)
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_phase5_diagnostics(
    *,
    fusioka_sum: pd.DataFrame,
    seamlines_sum: pd.DataFrame,
    calfire_rev_sum: pd.DataFrame,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: Fusioka pixel_20m empirical coverage vs alpha
    ax = axes[0]
    pix = fusioka_sum[fusioka_sum["eval_unit"] == "pixel_20m"].copy()
    if not pix.empty:
        labels = [
            f"{'LGB' if 'lightgbm' in r['model_name'] else 'XGB'}\n"
            f"{'Marg' if 'marginal' in r['cal_mode'] else 'Mond'}\n"
            f"a={r['alpha']:.2f}"
            for _, r in pix.iterrows()
        ]
        x = np.arange(len(labels))
        w = 0.28
        ax.bar(x - w, pd.to_numeric(pix["empirical_coverage_mean"], errors="coerce").fillna(0.0), width=w, label="All valid", color="#2b5c8f")
        ax.bar(x, pd.to_numeric(pix["empirical_fire_coverage_mean"], errors="coerce").fillna(0.0), width=w, label="Fire (y=1)", color="#d95f02")
        ax.bar(x + w, pd.to_numeric(pix["empirical_nonfire_coverage_mean"], errors="coerce").fillna(0.0), width=w, label="Non-fire (y=0)", color="#1b9e77")
        ax.axhline(0.95, color="#555555", ls="--", lw=1.0, label="0.95 / 0.90 ref")
        ax.axhline(0.90, color="#999999", ls=":", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Empirical Coverage (Diagnostic Only)")
        ax.set_title("A. Fusioka 20 m Empirical Coverage")
        ax.legend(fontsize=7.5, loc="lower left")
        ax.grid(axis="y", alpha=0.25)

    # Panel B: Stacked Safe / Review / Fire across Fusioka vs Seamlines (pixel_20m)
    ax = axes[1]
    sl_pix = seamlines_sum[seamlines_sum["eval_unit"] == "pixel_20m"].copy()
    bars_labels: list[str] = []
    safe_vals: list[float] = []
    rev_vals: list[float] = []
    fire_vals: list[float] = []
    for ds_lbl, df_sub in (("Fusioka", pix), ("Seamlines", sl_pix)):
        for _, r in df_sub.iterrows():
            mshort = "LGB" if "lightgbm" in r["model_name"] else "XGB"
            cshort = "Mg" if "marginal" in r["cal_mode"] else "Md"
            bars_labels.append(f"{ds_lbl}\n{mshort}-{cshort}-{r['alpha']:.2f}")
            safe_vals.append(float(r["safe_fraction_mean"]))
            rev_vals.append(float(r["uncertain_fraction_mean"]))
            fire_vals.append(float(r["fire_fraction_mean"]))
    if bars_labels:
        x2 = np.arange(len(bars_labels))
        s_arr = np.asarray(safe_vals)
        r_arr = np.asarray(rev_vals)
        f_arr = np.asarray(fire_vals)
        ax.bar(x2, s_arr, color="#4daf4a", label="{0} Safe")
        ax.bar(x2, r_arr, bottom=s_arr, color="#ff7f00", label="{0,1} Review")
        ax.bar(x2, f_arr, bottom=s_arr + r_arr, color="#e41a1c", label="{1} Fire")
        ax.set_xticks(x2)
        ax.set_xticklabels(bars_labels, fontsize=6.5, rotation=45, ha="right")
        ax.set_ylim(0.0, 1.02)
        ax.set_ylabel("Fraction of Valid Pixels (empty=0)")
        ax.set_title("B. Safe / Review / Fire Triage Fractions")
        ax.legend(fontsize=7.5, loc="lower left")
        ax.grid(axis="y", alpha=0.25)

    # Panel C: CalFire 233-Chip Analyst Review (Chip Recall vs Commission)
    ax = axes[2]
    if not calfire_rev_sum.empty:
        labels3 = [
            f"{'LGB' if 'lightgbm' in r['model_name'] else 'XGB'}\n"
            f"{'Marg' if 'marginal' in r['cal_mode'] else 'Mond'}\n"
            f"a={r['alpha']:.2f}"
            for _, r in calfire_rev_sum.iterrows()
        ]
        x3 = np.arange(len(labels3))
        w3 = 0.25
        ax.bar(x3 - w3, pd.to_numeric(calfire_rev_sum["confident_fire_chip_f1_mean"], errors="coerce").fillna(0.0), width=w3, label="{1} Fire Chip F1", color="#e41a1c")
        ax.bar(x3, pd.to_numeric(calfire_rev_sum["fire_or_review_chip_recall_mean"], errors="coerce").fillna(0.0), width=w3, label="{1 or Review} Recall", color="#377eb8")
        ax.bar(x3 + w3, pd.to_numeric(calfire_rev_sum["all_safe_hand_neg_specificity_mean"], errors="coerce").fillna(0.0), width=w3, label="All-Safe Neg Spec", color="#4daf4a")
        ax.set_xticks(x3)
        ax.set_xticklabels(labels3, fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Chip-Level Score")
        ax.set_title("C. CalFire 233-Chip Analyst Review")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "ConformalFire-MLDL Phase 5 (M5a) Full-Population Non-Empty Triage — Empirical Diagnostics Only",
        fontsize=11,
    )
    tmp_out = out_path.with_name(f".{out_path.name}.tmp.png")
    fig.savefig(tmp_out, dpi=180)
    plt.close(fig)
    os.replace(tmp_out, out_path)


def finalize_clean_nested_phase5(
    *,
    root: Path = REPO_ROOT,
    cfg_m2: dict[str, Any] | None = None,
    cfg_m4: dict[str, Any] | None = None,
    cfg_m5: dict[str, Any] | None = None,
    db_path: Path | None = None,
    expected_epochs: int | None = None,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    rebuild_subdir: str = CLEAN_REBUILD_SUBDIR,
) -> dict[str, Any]:
    """Validate clean nested rebuild provenance and atomically write final Phase 5 + rebuilt Phase 2-4 outputs."""
    root = Path(root)
    if cfg_m2 is None:
        cfg_m2 = load_config(root / "configs" / "m2_unet.yaml", root / "configs" / "base.yaml")
    if cfg_m4 is None:
        cfg_m4 = load_config(root / "configs" / "m4_hybrid.yaml", root / "configs" / "base.yaml")
    if cfg_m5 is None:
        cfg_m5 = load_config(root / "configs" / "m5_uq_xai.yaml", root / "configs" / "base.yaml")
    if db_path is None:
        db_path = resolve_repo_path(cfg_m5["paths"]["registry_db"], repo_root=root)

    audit = audit_clean_nested_provenance(
        root=root,
        cfg_m2=cfg_m2,
        cfg_m4=cfg_m4,
        cfg_m5=cfg_m5,
        db_path=db_path,
        expected_epochs=expected_epochs,
        folds=folds,
        rebuild_subdir=rebuild_subdir,
    )
    if not audit["can_proceed"]:
        raise CalibrationBlockedError(
            "Clean nested Phase 5 provenance audit failed; aborting before writing Phase 5 outputs or DB rows.",
            audit,
        )

    tables_dir = resolve_repo_path(cfg_m5["paths"]["tables_dir"], repo_root=root)
    figures_dir = resolve_repo_path(cfg_m5["paths"]["figures_dir"], repo_root=root)
    rebuild_dir = tables_dir / rebuild_subdir

    fusioka_rows: list[dict[str, Any]] = []
    seamlines_rows: list[dict[str, Any]] = []
    cf_rule_rows: list[dict[str, Any]] = []
    cf_rev_rows: list[dict[str, Any]] = []
    m2_v2_rows: list[dict[str, Any]] = []
    m4_v2_rows: list[dict[str, Any]] = []
    sl_v2_rows: list[dict[str, Any]] = []
    cfr_v2_rows: list[dict[str, Any]] = []
    cfv_v2_rows: list[dict[str, Any]] = []
    run_db_rows: list[dict[str, Any]] = []
    audit_db_rows: list[dict[str, Any]] = []
    comp_records: dict[str, Any] = {}

    cfg_m4_hash = compute_config_hash(cfg_m4)
    cfg_m5_hash = compute_config_hash(cfg_m5)
    seed = int(cfg_m5["project"]["seed"])
    split_manifest_id = str(cfg_m5["splits"]["split_manifest_id"])
    hw_profile_gbdt = str(cfg_m5.get("execution_target", "cpu_tabular_uq"))

    fold_csv_rel = "outputs/tables/phase5_m5a_fold_metrics.csv"
    fold_csv_path = resolve_repo_path(fold_csv_rel, repo_root=root)
    sum_csv_path = tables_dir / "phase5_m5a_summary.csv"
    seam_csv_path = tables_dir / "phase5_m5a_seamlines_metrics.csv"
    seam_sum_path = tables_dir / "phase5_m5a_seamlines_summary.csv"
    cf_rule_csv_path = tables_dir / "phase5_m5a_calfire_rule_mask_metrics.csv"
    cf_rule_sum_path = tables_dir / "phase5_m5a_calfire_rule_mask_summary.csv"
    cf_rev_csv_path = tables_dir / "phase5_m5a_calfire_analyst_review_metrics.csv"
    cf_rev_sum_path = tables_dir / "phase5_m5a_calfire_analyst_review_summary.csv"
    prov_json_path = tables_dir / "phase5_m5a_provenance.json"
    fig_path = figures_dir / "phase5_m5a_triage_diagnostics.png"

    for f in folds:
        f_int = int(f)
        comp = json.loads((rebuild_dir / f"fold{f_int}_complete.json").read_text(encoding="utf-8"))
        m5a = json.loads((rebuild_dir / f"fold{f_int}_m5a_results.json").read_text(encoding="utf-8"))
        p234 = json.loads((rebuild_dir / f"fold{f_int}_phase234_metrics.json").read_text(encoding="utf-8"))
        comp_records[str(f_int)] = comp

        fusioka_rows.extend(m5a["fusioka_rows"])
        seamlines_rows.extend(m5a["seamlines_rows"])
        cf_rule_rows.extend(m5a["calfire_rule_rows"])
        cf_rev_rows.extend(m5a["calfire_review_rows"])
        m2_v2_rows.extend(p234["m2_rows"])
        m4_v2_rows.extend(p234["m4_rows"])
        sl_v2_rows.extend(p234["seamlines_rows"])
        cfr_v2_rows.extend(p234["calfire_rule_rows"])
        cfv_v2_rows.extend(p234["calfire_review_rows"])

        # Rebuilt M4_nested_v2 rows in SQLite (distinct run_ids & model_name, leaving M2 baseline rows untouched)
        for m4r in p234["m4_rows"]:
            lib = "lightgbm" if "lightgbm" in str(m4r["model_name"]) else "xgboost"
            ckpt_rel = str(m4r["checkpoint_rel_path"])
            sl_match = next(
                (r for r in p234["seamlines_rows"] if r["model_name"] == m4r["model_name"]),
                {},
            )
            cfr_match = next(
                (r for r in p234["calfire_rule_rows"] if r["model_name"] == m4r["model_name"]),
                {},
            )
            cfv_match = next(
                (r for r in p234["calfire_review_rows"] if r["model_name"] == m4r["model_name"]),
                {},
            )
            run_db_rows.append(
                {
                    "run_id": f"m4_{lib}_{CLEAN_RUN_TAG}_fold{f_int}_{cfg_m4_hash[:8]}",
                    "model_stage": "M4",
                    "model_name": f"{m4r['model_name']}_{CLEAN_RUN_TAG}",
                    "outer_fold": f_int,
                    "status": "completed",
                    "config_hash": cfg_m4_hash,
                    "seed": seed,
                    "hardware_profile": hw_profile_gbdt,
                    "split_manifest_id": split_manifest_id,
                    "metric_contract_version": METRIC_CONTRACT_VERSION,
                    "threshold": float(m4r["threshold"]),
                    "threshold_selection_method": "inner_cluster_4fold_oof_fixed40_m2_nested_v2",
                    "tuning_split": "outer_train",
                    "micro_precision": float(m4r["micro_precision"]),
                    "micro_recall": float(m4r["micro_recall"]),
                    "micro_f1": float(m4r["micro_f1"]),
                    "micro_iou": float(m4r["micro_iou"]),
                    "scene_macro_f1": float(m4r["scene_macro_f1"]),
                    "scene_macro_iou": float(m4r["scene_macro_iou"]),
                    "pr_auc": float(m4r["pr_auc"]),
                    "iou_tiny_1_2px": m4r.get("iou_tiny_1_2px"),
                    "iou_small_3_10px": m4r.get("iou_small_3_10px"),
                    "iou_large_gt_10px": m4r.get("iou_large_gt_10px"),
                    "seamline_fp_rate": sl_match.get("seamline_fp_rate"),
                    "calfire_rule_mask_f1": cfr_match.get("calfire_rule_mask_f1"),
                    "calfire_rule_mask_iou": cfr_match.get("calfire_rule_mask_iou"),
                    "calfire_review_chip_agreement": cfv_match.get("calfire_review_chip_agreement"),
                    "calfire_review_component_agreement": cfv_match.get("calfire_review_component_agreement"),
                    "artifact_path": ckpt_rel,
                }
            )

        # Phase 5 M5a experiment_runs & conformal_audit rows
        m5a_df_f = pd.DataFrame(m5a["fusioka_rows"])
        for _, mname, _ in M4_MODEL_SPECS:
            sub_m = m5a_df_f[m5a_df_f["model_name"] == mname]
            m4_base = next(r for r in p234["m4_rows"] if r["model_name"] == mname)
            run_id = str(sub_m["run_id"].iloc[0])
            run_db_rows.append(
                {
                    "run_id": run_id,
                    "model_stage": "M5",
                    "model_name": f"m5a_{mname}",
                    "outer_fold": f_int,
                    "status": "completed",
                    "config_hash": cfg_m5_hash,
                    "seed": seed,
                    "hardware_profile": hw_profile_gbdt,
                    "split_manifest_id": split_manifest_id,
                    "metric_contract_version": METRIC_CONTRACT_VERSION,
                    "threshold": float(m4_base["threshold"]),
                    "threshold_selection_method": "inner_cluster_cross_conformal_nonempty_nested_v2",
                    "tuning_split": "outer_train",
                    "micro_f1": float(m4_base["micro_f1"]),
                    "scene_macro_f1": float(m4_base["scene_macro_f1"]),
                    "pr_auc": float(m4_base["pr_auc"]),
                    "artifact_path": fold_csv_rel,
                }
            )
            audit_db_rows.extend(m5a["audit_rows_by_model"][mname])

    # Write rebuilt Phase 2-4 CSVs cleanly under outputs/tables/m5_clean_v2/ (never overwriting original Phase 2-4)
    m2_v2_df = pd.DataFrame(m2_v2_rows)
    m4_v2_df = pd.DataFrame(m4_v2_rows)
    sl_v2_df = pd.DataFrame(sl_v2_rows)
    cfr_v2_df = pd.DataFrame(cfr_v2_rows)
    cfv_v2_df = pd.DataFrame(cfv_v2_rows)

    _atomic_write_csv(m2_v2_df, rebuild_dir / "m2_nested_v2_fold_metrics.csv")
    _atomic_write_csv(
        _summarize_grouped_means(
            m2_v2_df,
            ["model_stage", "model_name"],
            ["micro_precision", "micro_recall", "micro_f1", "micro_iou", "scene_macro_f1", "scene_macro_iou", "pr_auc", "iou_tiny_1_2px", "iou_small_3_10px", "iou_large_gt_10px"],
        ),
        rebuild_dir / "m2_nested_v2_summary.csv",
    )
    _atomic_write_csv(m4_v2_df, rebuild_dir / "m4_nested_v2_fold_metrics.csv")
    _atomic_write_csv(
        _summarize_grouped_means(
            m4_v2_df,
            ["model_stage", "model_name"],
            ["micro_precision", "micro_recall", "micro_f1", "micro_iou", "scene_macro_f1", "scene_macro_iou", "pr_auc", "iou_tiny_1_2px", "iou_small_3_10px", "iou_large_gt_10px", "tuned_n_trees"],
        ),
        rebuild_dir / "m4_nested_v2_summary.csv",
    )
    _atomic_write_csv(sl_v2_df, rebuild_dir / "phase4_seamlines_nested_v2_fold_metrics.csv")
    _atomic_write_csv(
        _summarize_grouped_means(
            sl_v2_df,
            ["model_stage", "model_name"],
            ["predicted_fire_pixels", "seamline_fp_rate", "fp_per_1m_valid_pixels", "fp_patch_rate", "fp_components_total"],
            extra_const={"has_human_ground_truth": False},
        ),
        rebuild_dir / "phase4_seamlines_nested_v2_summary.csv",
    )
    _atomic_write_csv(cfr_v2_df, rebuild_dir / "phase4_calfire_rule_mask_nested_v2_fold_metrics.csv")
    _atomic_write_csv(
        _summarize_grouped_means(
            cfr_v2_df,
            ["model_stage", "model_name"],
            ["calfire_rule_mask_precision", "calfire_rule_mask_recall", "calfire_rule_mask_f1", "calfire_rule_mask_iou", "calfire_rule_mask_scene_macro_f1", "calfire_rule_mask_pr_auc"],
            extra_const={"assessment_type": "swir_rule_mask_agreement_not_human_gt"},
        ),
        rebuild_dir / "phase4_calfire_rule_mask_nested_v2_summary.csv",
    )
    _atomic_write_csv(cfv_v2_df, rebuild_dir / "phase4_calfire_analyst_review_nested_v2_fold_metrics.csv")
    cfv_sum_df = _summarize_grouped_means(
        cfv_v2_df,
        ["model_stage", "model_name"],
        ["calfire_review_chip_agreement", "chip_recall", "chip_precision", "chip_f1", "calfire_review_component_agreement"],
        extra_const={"assessment_unit": "analyst_review_chip_and_component_units_only"},
    )
    _atomic_write_csv(cfv_sum_df, rebuild_dir / "phase4_calfire_analyst_review_nested_v2_summary.csv")

    # Optional read-only comparison against preserved original Phase 2-4 baseline summaries
    m2_sum_df = _summarize_grouped_means(
        m2_v2_df,
        ["model_stage", "model_name"],
        ["micro_precision", "micro_recall", "micro_f1", "micro_iou", "scene_macro_f1", "scene_macro_iou", "pr_auc", "iou_tiny_1_2px", "iou_small_3_10px", "iou_large_gt_10px"],
    )
    m4_sum_df = _summarize_grouped_means(
        m4_v2_df,
        ["model_stage", "model_name"],
        ["micro_precision", "micro_recall", "micro_f1", "micro_iou", "scene_macro_f1", "scene_macro_iou", "pr_auc", "iou_tiny_1_2px", "iou_small_3_10px", "iou_large_gt_10px", "tuned_n_trees"],
    )
    sl_sum_df = _summarize_grouped_means(
        sl_v2_df,
        ["model_stage", "model_name"],
        ["predicted_fire_pixels", "seamline_fp_rate", "fp_per_1m_valid_pixels", "fp_patch_rate", "fp_components_total"],
        extra_const={"has_human_ground_truth": False},
    )
    cfr_sum_df = _summarize_grouped_means(
        cfr_v2_df,
        ["model_stage", "model_name"],
        ["calfire_rule_mask_precision", "calfire_rule_mask_recall", "calfire_rule_mask_f1", "calfire_rule_mask_iou", "calfire_rule_mask_scene_macro_f1", "calfire_rule_mask_pr_auc"],
        extra_const={"assessment_type": "swir_rule_mask_agreement_not_human_gt"},
    )
    comp_rows: list[dict[str, Any]] = []
    base_m2_p = tables_dir / "m2_summary.csv"
    base_m4_p = tables_dir / "m4_summary.csv"
    base_sl_p = tables_dir / "phase4_seamlines_summary.csv"
    base_cfr_p = tables_dir / "phase4_calfire_rule_mask_summary.csv"
    base_cfv_p = tables_dir / "phase4_calfire_analyst_review_summary.csv"
    if base_m2_p.is_file() and base_m4_p.is_file():
        b_cv = pd.concat([pd.read_csv(base_m2_p), pd.read_csv(base_m4_p)], ignore_index=True)
        n_cv = pd.concat([m2_sum_df, m4_sum_df], ignore_index=True)
        b_sl = pd.read_csv(base_sl_p) if base_sl_p.is_file() else pd.DataFrame()
        b_cfr = pd.read_csv(base_cfr_p) if base_cfr_p.is_file() else pd.DataFrame()
        b_cfv = pd.read_csv(base_cfv_p) if base_cfv_p.is_file() else pd.DataFrame()
        for _, nr in n_cv.iterrows():
            st, mn = str(nr["model_stage"]), str(nr["model_name"])
            br = b_cv[(b_cv["model_stage"] == st) & (b_cv["model_name"] == mn)]
            if br.empty:
                continue
            b0 = br.iloc[0]
            b_micro = float(b0["fold_mean_micro_f1"] if "fold_mean_micro_f1" in b0 else b0["micro_f1_mean"])
            b_macro = float(b0["fold_mean_scene_macro_f1"] if "fold_mean_scene_macro_f1" in b0 else b0["scene_macro_f1_mean"])
            b_prauc = float(b0["fold_mean_pr_auc"] if "fold_mean_pr_auc" in b0 else b0["pr_auc_mean"])
            row_c: dict[str, Any] = {
                "model_stage": st,
                "model_name": mn,
                "baseline_micro_f1": b_micro,
                "nested_v2_micro_f1": float(nr["micro_f1_mean"]),
                "delta_micro_f1": float(nr["micro_f1_mean"]) - b_micro,
                "baseline_scene_macro_f1": b_macro,
                "nested_v2_scene_macro_f1": float(nr["scene_macro_f1_mean"]),
                "baseline_pr_auc": b_prauc,
                "nested_v2_pr_auc": float(nr["pr_auc_mean"]),
            }
            if not b_sl.empty:
                bsr = b_sl[(b_sl["model_stage"] == st) & (b_sl["model_name"] == mn)]
                nsr = sl_sum_df[(sl_sum_df["model_stage"] == st) & (sl_sum_df["model_name"] == mn)]
                if not bsr.empty and not nsr.empty:
                    row_c["baseline_seamline_fp_rate"] = float(bsr.iloc[0]["seamline_fp_rate_mean"])
                    row_c["nested_v2_seamline_fp_rate"] = float(nsr.iloc[0]["seamline_fp_rate_mean"])
            if not b_cfr.empty:
                bcr = b_cfr[(b_cfr["model_stage"] == st) & (b_cfr["model_name"] == mn)]
                ncr = cfr_sum_df[(cfr_sum_df["model_stage"] == st) & (cfr_sum_df["model_name"] == mn)]
                if not bcr.empty and not ncr.empty:
                    row_c["baseline_calfire_rule_f1"] = float(bcr.iloc[0]["calfire_rule_mask_f1_mean"])
                    row_c["nested_v2_calfire_rule_f1"] = float(ncr.iloc[0]["calfire_rule_mask_f1_mean"])
            if not b_cfv.empty:
                bvr = b_cfv[(b_cfv["model_stage"] == st) & (b_cfv["model_name"] == mn)]
                nvr = cfv_sum_df[(cfv_sum_df["model_stage"] == st) & (cfv_sum_df["model_name"] == mn)]
                if not bvr.empty and not nvr.empty:
                    bvr0 = bvr.iloc[0]
                    nvr0 = nvr.iloc[0]
                    b_chip_key = "calfire_review_chip_agreement_mean" if "calfire_review_chip_agreement_mean" in bvr0 else "chip_agreement_mean"
                    n_chip_key = "calfire_review_chip_agreement_mean" if "calfire_review_chip_agreement_mean" in nvr0 else "chip_agreement_mean"
                    b_comp_key = "calfire_review_component_agreement_mean" if "calfire_review_component_agreement_mean" in bvr0 else "component_overlap_f1_mean"
                    n_comp_key = "calfire_review_component_agreement_mean" if "calfire_review_component_agreement_mean" in nvr0 else "component_overlap_f1_mean"
                    row_c["baseline_calfire_chip_agreement"] = float(bvr0[b_chip_key])
                    row_c["nested_v2_calfire_chip_agreement"] = float(nvr0[n_chip_key])
                    if b_comp_key in bvr0 and n_comp_key in nvr0:
                        row_c["baseline_calfire_component_agreement"] = float(bvr0[b_comp_key])
                        row_c["nested_v2_calfire_component_agreement"] = float(nvr0[n_comp_key])
            comp_rows.append(row_c)
    if comp_rows:
        _atomic_write_csv(pd.DataFrame(comp_rows), rebuild_dir / "nested_v2_vs_baseline_comparison.csv")

    # Assemble & write Phase 5 M5a CSVs and summaries
    fusioka_df = pd.DataFrame(fusioka_rows)
    seamlines_df = pd.DataFrame(seamlines_rows)
    cf_rule_df = pd.DataFrame(cf_rule_rows)
    cf_rev_df = pd.DataFrame(cf_rev_rows)

    fusioka_sum_cols = [
        "q_hat_0",
        "q_hat_1",
        "empirical_coverage",
        "empirical_fire_coverage",
        "empirical_nonfire_coverage",
        "safe_fraction",
        "uncertain_fraction",
        "fire_fraction",
        "fire_or_review_fraction",
        "empty_fraction",
        "raw_empty_rate",
        "mean_set_size",
        "bg_commission_rate",
        "bg_abstention_rate",
        "patch_all_safe_rate",
        "patch_with_review_rate",
        "patch_with_confident_fire_rate",
    ]
    fusioka_sum_df = _summarize_grouped_means(
        fusioka_df,
        ["model_name", "cal_mode", "alpha", "eval_unit"],
        fusioka_sum_cols,
        extra_const={
            "coverage_claim": COVERAGE_CLAIM,
            "claim_finite_sample_coverage": False,
            "claim_out_of_region_guarantee": False,
        },
    )
    seamlines_sum_df = _summarize_grouped_means(
        seamlines_df,
        ["model_name", "cal_mode", "alpha", "eval_unit"],
        [
            "q_hat_0",
            "q_hat_1",
            "safe_fraction",
            "uncertain_fraction",
            "fire_fraction",
            "fire_or_review_fraction",
            "empty_fraction",
            "raw_empty_rate",
            "mean_set_size",
            "bg_commission_rate",
            "bg_abstention_rate",
            "patch_all_safe_rate",
            "patch_with_review_rate",
            "patch_with_confident_fire_rate",
        ],
        extra_const={"dataset": "fusioka_seamlines", "has_human_ground_truth": False, "coverage_claim": COVERAGE_CLAIM},
    )
    cf_rule_sum_df = _summarize_grouped_means(
        cf_rule_df,
        ["model_name", "cal_mode", "alpha", "eval_unit"],
        fusioka_sum_cols,
        extra_const={
            "dataset": "calfire_s2_25fires",
            "assessment_type": "swir_rule_mask_agreement_not_human_gt",
            "coverage_claim": COVERAGE_CLAIM,
        },
    )
    cf_rev_sum_df = _summarize_grouped_means(
        cf_rev_df,
        ["model_name", "cal_mode", "alpha"],
        [
            "q_hat_0",
            "q_hat_1",
            "confident_fire_chip_agreement",
            "confident_fire_chip_recall",
            "confident_fire_chip_precision",
            "confident_fire_chip_f1",
            "confident_fire_chip_commission_rate",
            "review_escalation_hand_pos_rate",
            "review_escalation_hand_neg_rate",
            "fire_or_review_chip_agreement",
            "fire_or_review_chip_recall",
            "fire_or_review_chip_f1",
            "all_safe_hand_neg_specificity",
            "confident_fire_component_overlap_precision",
            "confident_fire_component_overlap_recall",
            "confident_fire_component_overlap_f1",
            "fire_or_review_component_overlap_precision",
            "fire_or_review_component_overlap_recall",
            "fire_or_review_component_overlap_f1",
        ],
        extra_const={
            "dataset": "calfire_s2_25fires",
            "assessment_unit": "analyst_review_chip_and_component_units_only",
            "pixel_human_gt_coverage_claimed": False,
        },
    )

    _atomic_write_csv(fusioka_df, fold_csv_path)
    _atomic_write_csv(fusioka_sum_df, sum_csv_path)
    _atomic_write_csv(seamlines_df, seam_csv_path)
    _atomic_write_csv(seamlines_sum_df, seam_sum_path)
    _atomic_write_csv(cf_rule_df, cf_rule_csv_path)
    _atomic_write_csv(cf_rule_sum_df, cf_rule_sum_path)
    _atomic_write_csv(cf_rev_df, cf_rev_csv_path)
    _atomic_write_csv(cf_rev_sum_df, cf_rev_sum_path)

    _plot_phase5_diagnostics(
        fusioka_sum=fusioka_sum_df,
        seamlines_sum=seamlines_sum_df,
        calfire_rev_sum=cf_rev_sum_df,
        out_path=fig_path,
    )

    prov_payload = {
        "generated_at": utc_now_iso(),
        "clean_rebuild_tag": CLEAN_RUN_TAG,
        "split_manifest_id": split_manifest_id,
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "cfg_m2_hash": compute_config_hash(cfg_m2),
        "cfg_m4_hash": cfg_m4_hash,
        "cfg_m5_hash": cfg_m5_hash,
        "coverage_claim": COVERAGE_CLAIM,
        "claim_finite_sample_coverage": False,
        "claim_out_of_region_guarantee": False,
        "quantile_method": "higher",
        "use_mapie": False,
        "nonempty_rule": "route_empty_to_review",
        "cal_prediction_source": "nested_pair_oof_m4_with_3model_blind_m2_ensemble_full_valid_outer_train",
        "eval_prediction_source": "m4_refit_on_outer_train_with_4model_m2_ensemble",
        "audit": audit,
        "folds": comp_records,
        "outputs": {
            "fold_metrics_csv": fold_csv_rel,
            "summary_csv": "outputs/tables/phase5_m5a_summary.csv",
            "seamlines_metrics_csv": "outputs/tables/phase5_m5a_seamlines_metrics.csv",
            "seamlines_summary_csv": "outputs/tables/phase5_m5a_seamlines_summary.csv",
            "calfire_rule_mask_metrics_csv": "outputs/tables/phase5_m5a_calfire_rule_mask_metrics.csv",
            "calfire_rule_mask_summary_csv": "outputs/tables/phase5_m5a_calfire_rule_mask_summary.csv",
            "calfire_analyst_review_metrics_csv": "outputs/tables/phase5_m5a_calfire_analyst_review_metrics.csv",
            "calfire_analyst_review_summary_csv": "outputs/tables/phase5_m5a_calfire_analyst_review_summary.csv",
            "diagnostic_figure": "outputs/figures/phase5_m5a_triage_diagnostics.png",
        },
    }
    _atomic_write_json(prov_payload, prov_json_path)

    conn = init_registry(db_path)
    try:
        for r in run_db_rows:
            upsert_experiment_run(conn, r)
        for a in audit_db_rows:
            insert_conformal_audit(conn, a)
        reg_audit = audit_registry(conn, repo_root=root, require_empty_normalization_stats=False)
    finally:
        conn.close()

    return {
        "status": "completed",
        "fold_metrics_csv": str(fold_csv_path),
        "summary_csv": str(sum_csv_path),
        "seamlines_csv": str(seam_csv_path),
        "seamlines_summary_csv": str(seam_sum_path),
        "calfire_rule_csv": str(cf_rule_csv_path),
        "calfire_rule_summary_csv": str(cf_rule_sum_path),
        "calfire_review_csv": str(cf_rev_csv_path),
        "calfire_review_summary_csv": str(cf_rev_sum_path),
        "provenance_json": str(prov_json_path),
        "diagnostic_figure": str(fig_path),
        "n_conformal_audit_rows": len(audit_db_rows),
        "registry_audit": reg_audit,
    }


def run_phase5_conformal(
    *,
    root: Path = REPO_ROOT,
    cfg_m5: dict[str, Any] | None = None,
    cfg_m2: dict[str, Any] | None = None,
    cfg_m4: dict[str, Any] | None = None,
    db_path: Path | None = None,
    source: str = "baseline_oof",
    generate_if_missing: bool = False,
    folds: Sequence[int] | None = None,
    epochs: int | None = None,
) -> dict[str, Any]:
    """Audit calibration suitability and run Phase 5 M5a when verified clean inputs exist or are built cleanly."""
    root = Path(root)
    if cfg_m5 is None:
        cfg_m5 = load_config(root / "configs" / "m5_uq_xai.yaml", root / "configs" / "base.yaml")
    if db_path is None:
        db_path = resolve_repo_path(cfg_m5["paths"]["registry_db"], repo_root=root)

    if source == "baseline_oof":
        audit = audit_checkout_calibration_suitability(root=root, cfg_m5=cfg_m5, db_path=db_path)
        if not audit["can_proceed"]:
            raise CalibrationBlockedError(
                "Phase 5 M5a calibration is blocked on original baseline_oof: saved "
                "stage2_oof_probs_fold*.parquet predictions cover only ~0.05% D-03 sampled pixels "
                "and include held-out cluster influence on tuned_n_trees and M2 best_epoch.",
                audit,
            )
        raise NotImplementedError(
            "Full-population clean outer_train M2+M4 predictors must be wired via run_phase5_from_clean_predictors."
        )

    if source != "clean_nested_v2":
        raise ValueError(f"Unsupported Phase 5 source={source!r}; expected 'baseline_oof' or 'clean_nested_v2'")

    if cfg_m2 is None:
        cfg_m2 = load_config(root / "configs" / "m2_unet.yaml", root / "configs" / "base.yaml")
    if cfg_m4 is None:
        cfg_m4 = load_config(root / "configs" / "m4_hybrid.yaml", root / "configs" / "base.yaml")
    target_folds = tuple(int(f) for f in (folds if folds is not None else (0, 1, 2, 3, 4)))

    if generate_if_missing:
        from src.uq_xai.clean_rebuild import run_clean_nested_rebuild

        run_clean_nested_rebuild(
            root=root,
            cfg_m2=cfg_m2,
            cfg_m4=cfg_m4,
            cfg_m5=cfg_m5,
            db_path=db_path,
            folds=target_folds,
            epochs=epochs,
        )

    return finalize_clean_nested_phase5(
        root=root,
        cfg_m2=cfg_m2,
        cfg_m4=cfg_m4,
        cfg_m5=cfg_m5,
        db_path=db_path,
        expected_epochs=epochs,
        folds=target_folds,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and run Phase 5 M5a conformal fire triage.")
    parser.add_argument("--audit-only", action="store_true", default=False)
    parser.add_argument(
        "--source",
        choices=["baseline_oof", "clean_nested_v2"],
        default="baseline_oof",
        help="Audit/run against original baseline OOF or clean nested rebuild inputs.",
    )
    parser.add_argument(
        "--rebuild-clean",
        action="store_true",
        default=False,
        help="Generate/resume verified leak-free nested Stage-1 + Stage-2 full-pop predictors, then run Phase 5.",
    )
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    source = "clean_nested_v2" if args.rebuild_clean else args.source

    if args.audit_only:
        if source == "clean_nested_v2":
            report = audit_clean_nested_provenance(
                REPO_ROOT,
                expected_epochs=args.epochs,
                folds=tuple(args.folds) if args.folds is not None else (0, 1, 2, 3, 4),
            )
        else:
            report = audit_checkout_calibration_suitability(REPO_ROOT)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["can_proceed"] else 2

    try:
        res = run_phase5_conformal(
            root=REPO_ROOT,
            source=source,
            generate_if_missing=bool(args.rebuild_clean),
            folds=args.folds,
            epochs=args.epochs,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    except CalibrationBlockedError as exc:
        print(json.dumps({"status": "blocked", "error": str(exc), "audit": exc.audit_report}, indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
