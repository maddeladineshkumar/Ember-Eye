"""Frozen D-04 Metric Contract v1.0: micro, positive-scene macro, PR-AUC, and 8-CC size-stratified IoU."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import label as ndimage_label
from sklearn.metrics import average_precision_score

METRIC_CONTRACT_VERSION = "v1.0"
STRUCT_8 = np.ones((3, 3), dtype=np.int32)
SIZE_BINS: tuple[str, str, str] = ("tiny_1_2px", "small_3_10px", "large_gt_10px")
BIN_RANK: dict[str, int] = {name: idx for idx, name in enumerate(SIZE_BINS)}
B_RULE_NAMES: tuple[str, ...] = ("Kato", "Liu", "Murphy", "Voting", "Intersection")


def classify_size_bin(area_px: int) -> str:
    """Map an 8-connected component pixel area to its frozen D-04 size bin."""
    if area_px <= 0:
        raise ValueError(f"Component area must be >= 1, got {area_px}")
    if area_px <= 2:
        return "tiny_1_2px"
    if area_px <= 10:
        return "small_3_10px"
    return "large_gt_10px"


def combine_b_rules(
    kato: np.ndarray,
    liu: np.ndarray,
    murphy: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute the 5 deterministic B_RULES binary masks from raw rule arrays."""
    k_arr = np.asarray(kato)
    l_arr = np.asarray(liu)
    m_arr = np.asarray(murphy)
    if k_arr.ndim != 2 or not (k_arr.shape == l_arr.shape == m_arr.shape):
        raise ValueError(
            f"Expected matching 2D rule mask shapes, got {k_arr.shape}, {l_arr.shape}, {m_arr.shape}"
        )
    k_bin = k_arr > 0
    l_bin = l_arr > 0
    m_bin = m_arr > 0
    votes = k_bin.astype(np.uint8) + l_bin.astype(np.uint8) + m_bin.astype(np.uint8)
    return {
        "Kato": k_bin,
        "Liu": l_bin,
        "Murphy": m_bin,
        "Voting": votes >= 2,
        "Intersection": votes == 3,
    }


def compute_binary_metrics_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute D-04 Precision, Recall, F1, and IoU with locked zero-division semantics."""
    tp_i, fp_i, fn_i = int(tp), int(fp), int(fn)
    precision = float(tp_i / (tp_i + fp_i)) if (tp_i + fp_i) > 0 else 0.0
    recall = float(tp_i / (tp_i + fn_i)) if (tp_i + fn_i) > 0 else 0.0
    f1_denom = 2 * tp_i + fp_i + fn_i
    f1 = float((2 * tp_i) / f1_denom) if f1_denom > 0 else 1.0
    iou_denom = tp_i + fp_i + fn_i
    iou = float(tp_i / iou_denom) if iou_denom > 0 else 1.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
    }


def compute_patch_confusion_and_size_bins(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    valid_mask: np.ndarray,
    *,
    precomputed_gt: tuple[np.ndarray, int, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute valid-pixel confusion counts and 8-CC size-stratified TP/FP/FN for one patch.

    Enforces exact conservation:
      sum_b TP_b == TP, sum_b FP_b == FP, sum_b FN_b == FN.
    """
    valid_b = np.asarray(valid_mask, dtype=bool)
    gt_arr = np.asarray(gt_mask)
    pred_arr = np.asarray(pred_mask)
    if valid_b.ndim != 2 or gt_arr.shape != valid_b.shape or pred_arr.shape != valid_b.shape:
        raise ValueError(
            f"Expected matching 2D shapes for gt/pred/valid, got {gt_arr.shape}, {pred_arr.shape}, {valid_b.shape}"
        )
    if precomputed_gt is not None and precomputed_gt[0].shape != valid_b.shape:
        raise ValueError(
            f"precomputed_gt shape {precomputed_gt[0].shape} does not match valid_mask shape {valid_b.shape}"
        )
    gt_v = (gt_arr > 0) & valid_b
    pred_v = (pred_arr > 0) & valid_b

    tp = int(np.count_nonzero(pred_v & gt_v))
    fp = int(np.count_nonzero(pred_v & (~gt_v)))
    fn = int(np.count_nonzero((~pred_v) & gt_v))
    valid_px = int(np.count_nonzero(valid_b))
    tn = valid_px - tp - fp - fn

    bin_counts: dict[str, dict[str, int]] = {
        b: {"tp": 0, "fp": 0, "fn": 0} for b in SIZE_BINS
    }

    if tp == 0 and fp == 0 and fn == 0:
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "valid_pixels": valid_px,
            "gt_fire_pixels": 0,
            "bin_counts": bin_counts,
        }

    has_gt = (tp + fn) > 0
    has_pred = (tp + fp) > 0

    if not has_gt:
        # Only predicted components exist (all FP).
        pred_labels, n_pred = ndimage_label(pred_v, structure=STRUCT_8)
        areas = np.bincount(pred_labels.ravel(), minlength=n_pred + 1)[1:]
        if areas.size:
            bin_counts["tiny_1_2px"]["fp"] += int(areas[(areas >= 1) & (areas <= 2)].sum())
            bin_counts["small_3_10px"]["fp"] += int(areas[(areas >= 3) & (areas <= 10)].sum())
            bin_counts["large_gt_10px"]["fp"] += int(areas[areas >= 11].sum())
    elif not has_pred:
        # Only GT components exist (all FN).
        if precomputed_gt is not None:
            gt_labels, n_gt, gt_areas = precomputed_gt
        else:
            gt_labels, n_gt = ndimage_label(gt_v, structure=STRUCT_8)
            gt_areas = np.bincount(gt_labels.ravel(), minlength=n_gt + 1)
        areas = gt_areas[1:]
        if areas.size:
            bin_counts["tiny_1_2px"]["fn"] += int(areas[(areas >= 1) & (areas <= 2)].sum())
            bin_counts["small_3_10px"]["fn"] += int(areas[(areas >= 3) & (areas <= 10)].sum())
            bin_counts["large_gt_10px"]["fn"] += int(areas[areas >= 11].sum())
    else:
        if precomputed_gt is not None:
            gt_labels, n_gt, gt_areas = precomputed_gt
        else:
            gt_labels, n_gt = ndimage_label(gt_v, structure=STRUCT_8)
            gt_areas = np.bincount(gt_labels.ravel(), minlength=n_gt + 1)

        gt_flat = gt_labels.ravel()
        pred_flat = pred_v.ravel()
        gt_v_flat = gt_v.ravel()

        gt_tp = np.bincount(gt_flat[pred_flat], minlength=n_gt + 1)
        gt_fn = gt_areas - gt_tp
        for gid in range(1, n_gt + 1):
            bname = classify_size_bin(int(gt_areas[gid]))
            bin_counts[bname]["tp"] += int(gt_tp[gid])
            bin_counts[bname]["fn"] += int(gt_fn[gid])

        pred_labels, n_pred = ndimage_label(pred_v, structure=STRUCT_8)
        pred_flat_lbl = pred_labels.ravel()
        pred_areas = np.bincount(pred_flat_lbl, minlength=n_pred + 1)
        pred_fp = np.bincount(pred_flat_lbl[~gt_v_flat], minlength=n_pred + 1)

        # Find overlaps between predicted components and GT components.
        best_gt_for_pred: dict[int, int] = {}
        ov_mask = pred_flat & gt_v_flat
        if ov_mask.any():
            p_ov = pred_flat_lbl[ov_mask].astype(np.int64)
            g_ov = gt_flat[ov_mask].astype(np.int64)
            stride = np.int64(n_gt + 1)
            uniq_pairs, ov_counts = np.unique(p_ov * stride + g_ov, return_counts=True)
            best_score_for_pred: dict[int, tuple[int, int, int, int]] = {}
            for pair_val, ov_area_np in zip(uniq_pairs, ov_counts):
                pid = int(pair_val // stride)
                gid = int(pair_val % stride)
                g_area = int(gt_areas[gid])
                b_rank = BIN_RANK[classify_size_bin(g_area)]
                # D-04 tie-breaker: largest overlap, then largest GT component, then smallest bin.
                score = (int(ov_area_np), g_area, -b_rank, -gid)
                if pid not in best_score_for_pred or score > best_score_for_pred[pid]:
                    best_score_for_pred[pid] = score
                    best_gt_for_pred[pid] = gid

        for pid in range(1, n_pred + 1):
            fp_cnt = int(pred_fp[pid])
            if fp_cnt == 0:
                continue
            if pid in best_gt_for_pred:
                gid = best_gt_for_pred[pid]
                bname = classify_size_bin(int(gt_areas[gid]))
            else:
                bname = classify_size_bin(int(pred_areas[pid]))
            bin_counts[bname]["fp"] += fp_cnt

    if sum(bin_counts[b]["tp"] for b in SIZE_BINS) != tp:
        raise AssertionError("Size-bin TP conservation failed")
    if sum(bin_counts[b]["fp"] for b in SIZE_BINS) != fp:
        raise AssertionError("Size-bin FP conservation failed")
    if sum(bin_counts[b]["fn"] for b in SIZE_BINS) != fn:
        raise AssertionError("Size-bin FN conservation failed")

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "valid_pixels": valid_px,
        "gt_fire_pixels": tp + fn,
        "bin_counts": bin_counts,
    }


@dataclass
class TileStats:
    """Additive confusion and size-bin counts for a single scene/tile."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    valid_pixels: int = 0
    gt_fire_pixels: int = 0
    bin_counts: dict[str, dict[str, int]] = field(
        default_factory=lambda: {b: {"tp": 0, "fp": 0, "fn": 0} for b in SIZE_BINS}
    )

    def add_patch(self, patch_res: dict[str, Any]) -> None:
        self.tp += int(patch_res["tp"])
        self.fp += int(patch_res["fp"])
        self.fn += int(patch_res["fn"])
        self.tn += int(patch_res["tn"])
        self.valid_pixels += int(patch_res["valid_pixels"])
        self.gt_fire_pixels += int(patch_res["gt_fire_pixels"])
        for b in SIZE_BINS:
            self.bin_counts[b]["tp"] += int(patch_res["bin_counts"][b]["tp"])
            self.bin_counts[b]["fp"] += int(patch_res["bin_counts"][b]["fp"])
            self.bin_counts[b]["fn"] += int(patch_res["bin_counts"][b]["fn"])


class TileMetricsAccumulator:
    """Accumulates patch-level D-04 confusion & size-bin stats grouped by `tile_id`."""

    def __init__(self, *, streaming_ap: bool = False) -> None:
        self.tiles: dict[str, TileStats] = {}
        self.streaming_ap = bool(streaming_ap)
        self._ap_meter: StreamingLogitFloat16AP | None = (
            StreamingLogitFloat16AP() if self.streaming_ap else None
        )
        self._y_chunks: list[np.ndarray] = []
        self._p_chunks: list[np.ndarray] = []
        self._tile_chunks: list[str] = []
        self._expect_probs: bool | None = None

    def add_patch(
        self,
        tile_id: str,
        gt_mask: np.ndarray,
        pred_mask: np.ndarray,
        valid_mask: np.ndarray,
        *,
        probs: np.ndarray | None = None,
        precomputed_gt: tuple[np.ndarray, int, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        has_probs = probs is not None
        if self._expect_probs is None:
            self._expect_probs = has_probs
        elif has_probs != self._expect_probs:
            raise ValueError("Cannot mix probs=None and probs!=None within one TileMetricsAccumulator")

        valid_b = np.asarray(valid_mask, dtype=bool)
        if probs is not None:
            prob_arr = np.asarray(probs)
            if prob_arr.shape != valid_b.shape:
                raise ValueError(
                    f"probs shape {prob_arr.shape} does not match valid_mask shape {valid_b.shape}"
                )
            if valid_b.any():
                valid_p = prob_arr[valid_b]
                if not np.isfinite(valid_p).all():
                    raise ValueError(f"Non-finite probability values detected on valid pixels for tile {tile_id}")

        patch_res = compute_patch_confusion_and_size_bins(
            gt_mask, pred_mask, valid_b, precomputed_gt=precomputed_gt
        )
        if tile_id not in self.tiles:
            self.tiles[tile_id] = TileStats()
        self.tiles[tile_id].add_patch(patch_res)

        if probs is not None:
            if valid_b.any():
                if self.streaming_ap:
                    assert self._ap_meter is not None
                    self._ap_meter.add_probs(
                        np.asarray(gt_mask)[valid_b] > 0,
                        np.asarray(probs)[valid_b],
                    )
                else:
                    self._y_chunks.append((np.asarray(gt_mask)[valid_b] > 0).astype(np.uint8))
                    self._p_chunks.append(np.asarray(probs)[valid_b])
                    self._tile_chunks.append(tile_id)
        return patch_res

    def evaluate_tiles(self, tile_subset: set[str] | None = None) -> dict[str, Any]:
        """Aggregate micro, positive-scene macro, zero-fire tile FPR, PR-AUC, and size-bin IoU."""
        selected = (
            {t: self.tiles[t] for t in sorted(tile_subset) if t in self.tiles}
            if tile_subset is not None
            else dict(sorted(self.tiles.items()))
        )
        if not selected:
            raise ValueError("No tiles available to evaluate")

        micro_tp = sum(ts.tp for ts in selected.values())
        micro_fp = sum(ts.fp for ts in selected.values())
        micro_fn = sum(ts.fn for ts in selected.values())
        micro_tn = sum(ts.tn for ts in selected.values())
        valid_pixels = sum(ts.valid_pixels for ts in selected.values())
        micro = compute_binary_metrics_from_counts(micro_tp, micro_fp, micro_fn)

        pos_f1s: list[float] = []
        pos_ious: list[float] = []
        zero_fp = 0
        zero_valid = 0
        zero_tiles: list[str] = []
        pos_tiles: list[str] = []

        for tid, ts in selected.items():
            if ts.gt_fire_pixels > 0:
                pos_tiles.append(tid)
                tm = compute_binary_metrics_from_counts(ts.tp, ts.fp, ts.fn)
                pos_f1s.append(tm["f1"])
                pos_ious.append(tm["iou"])
            else:
                zero_tiles.append(tid)
                zero_fp += ts.fp
                zero_valid += ts.valid_pixels

        scene_macro_f1 = float(np.mean(pos_f1s)) if pos_f1s else None
        scene_macro_iou = float(np.mean(pos_ious)) if pos_ious else None
        zero_fire_tile_fp_rate = float(zero_fp / zero_valid) if zero_valid > 0 else None

        bin_totals: dict[str, dict[str, int]] = {
            b: {"tp": 0, "fp": 0, "fn": 0} for b in SIZE_BINS
        }
        for ts in selected.values():
            for b in SIZE_BINS:
                bin_totals[b]["tp"] += ts.bin_counts[b]["tp"]
                bin_totals[b]["fp"] += ts.bin_counts[b]["fp"]
                bin_totals[b]["fn"] += ts.bin_counts[b]["fn"]

        if sum(bin_totals[b]["tp"] for b in SIZE_BINS) != micro_tp:
            raise AssertionError("Fold size-bin TP conservation failed")
        if sum(bin_totals[b]["fp"] for b in SIZE_BINS) != micro_fp:
            raise AssertionError("Fold size-bin FP conservation failed")
        if sum(bin_totals[b]["fn"] for b in SIZE_BINS) != micro_fn:
            raise AssertionError("Fold size-bin FN conservation failed")

        bin_metrics: dict[str, Any] = {}
        for b in SIZE_BINS:
            bt = bin_totals[b]
            denom_iou = bt["tp"] + bt["fp"] + bt["fn"]
            denom_rec = bt["tp"] + bt["fn"]
            bin_metrics[f"iou_{b}"] = float(bt["tp"] / denom_iou) if denom_iou > 0 else None
            bin_metrics[f"recall_{b}"] = float(bt["tp"] / denom_rec) if denom_rec > 0 else None
            bin_metrics[f"tp_{b}"] = bt["tp"]
            bin_metrics[f"fp_{b}"] = bt["fp"]
            bin_metrics[f"fn_{b}"] = bt["fn"]

        pr_auc: float | None = None
        if self.streaming_ap:
            if tile_subset is not None:
                raise ValueError("TileMetricsAccumulator(streaming_ap=True) requires tile_subset=None")
            assert self._ap_meter is not None
            pr_auc = self._ap_meter.finalize()
        elif self._y_chunks:
            target_set = set(selected.keys())
            ys = [y for y, tid in zip(self._y_chunks, self._tile_chunks) if tid in target_set]
            ps = [p for p, tid in zip(self._p_chunks, self._tile_chunks) if tid in target_set]
            if ys:
                y_all = np.concatenate(ys)
                p_all = np.concatenate(ps)
                if int(y_all.sum()) > 0:
                    pr_auc = float(average_precision_score(y_all, p_all))

        return {
            "metric_contract_version": METRIC_CONTRACT_VERSION,
            "micro_tp": micro_tp,
            "micro_fp": micro_fp,
            "micro_fn": micro_fn,
            "micro_tn": micro_tn,
            "valid_pixels": valid_pixels,
            "gt_fire_pixels": micro_tp + micro_fn,
            "micro_precision": micro["precision"],
            "micro_recall": micro["recall"],
            "micro_f1": micro["f1"],
            "micro_iou": micro["iou"],
            "scene_macro_f1": scene_macro_f1,
            "scene_macro_iou": scene_macro_iou,
            "positive_scene_count": len(pos_tiles),
            "zero_fire_scene_count": len(zero_tiles),
            "zero_fire_tile_fp_pixels": zero_fp,
            "zero_fire_tile_valid_pixels": zero_valid,
            "zero_fire_tile_fp_rate": zero_fire_tile_fp_rate,
            "pr_auc": pr_auc,
            **bin_metrics,
        }


def evaluate_split_predictions(
    tile_ids: Sequence[str],
    gt_masks: Sequence[np.ndarray],
    pred_masks: Sequence[np.ndarray],
    valid_masks: Sequence[np.ndarray],
    *,
    probs: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate a collection of patches directly under Metric Contract v1.0."""
    if not (len(tile_ids) == len(gt_masks) == len(pred_masks) == len(valid_masks)):
        raise ValueError("Mismatched sequence lengths passed to evaluate_split_predictions")
    if probs is not None and len(probs) != len(tile_ids):
        raise ValueError("Mismatched probs length passed to evaluate_split_predictions")

    acc = TileMetricsAccumulator()
    for idx, (tid, gt, pred, valid) in enumerate(zip(tile_ids, gt_masks, pred_masks, valid_masks)):
        p = probs[idx] if probs is not None else None
        acc.add_patch(tid, gt, pred, valid, probs=p)
    return acc.evaluate_tiles()


def select_threshold_oof(
    tile_ids: Sequence[str],
    gt_masks: Sequence[np.ndarray],
    prob_maps: Sequence[np.ndarray],
    valid_masks: Sequence[np.ndarray],
    *,
    grid_min: float = 0.05,
    grid_max: float = 0.95,
    grid_steps: int = 181,
) -> tuple[float, float]:
    """Tune binary cutoff `tau*` maximizing `scene_macro_f1` with D-04 tie-breaking.

    Tie-breaking:
      1. Candidates within `1e-12` of max `scene_macro_f1`.
      2. Closest to `0.50` (within `1e-12`).
      3. Lowest threshold (favoring active-fire recall).
    """
    if not (len(tile_ids) == len(gt_masks) == len(prob_maps) == len(valid_masks)):
        raise ValueError("Mismatched sequence lengths passed to select_threshold_oof")
    if grid_steps < 1:
        raise ValueError(f"grid_steps must be >= 1, got {grid_steps}")
    if grid_min > grid_max:
        raise ValueError(f"grid_min ({grid_min}) must be <= grid_max ({grid_max})")

    taus = np.linspace(grid_min, grid_max, grid_steps)
    # Pre-flatten valid pixels grouped by tile_id for fast vectorized sweep.
    tile_gt: dict[str, list[np.ndarray]] = {}
    tile_p: dict[str, list[np.ndarray]] = {}
    for tid, gt, prob, valid in zip(tile_ids, gt_masks, prob_maps, valid_masks):
        v = np.asarray(valid, dtype=bool)
        gt_arr = np.asarray(gt)
        prob_arr = np.asarray(prob)
        if v.ndim != 2 or gt_arr.shape != v.shape or prob_arr.shape != v.shape:
            raise ValueError(
                f"Expected matching 2D shapes in select_threshold_oof for {tid}, got {gt_arr.shape}, {prob_arr.shape}, {v.shape}"
            )
        if not v.any():
            continue
        p_valid = prob_arr[v]
        if not np.isfinite(p_valid).all():
            raise ValueError(f"Non-finite probability values detected on valid pixels for tile {tid}")
        tile_gt.setdefault(tid, []).append(gt_arr[v] > 0)
        tile_p.setdefault(tid, []).append(p_valid)

    pos_tiles: list[tuple[np.ndarray, np.ndarray]] = []
    for tid in sorted(tile_gt):
        y_vec = np.concatenate(tile_gt[tid])
        if y_vec.any():
            pos_tiles.append((y_vec, np.concatenate(tile_p[tid])))

    if not pos_tiles:
        raise ValueError("Cannot tune threshold on a split with zero positive-fire scenes")

    scores: list[tuple[float, float]] = []
    for tau_raw in taus:
        tau = float(round(float(tau_raw), 10))
        f1s: list[float] = []
        for y_vec, p_vec in pos_tiles:
            pred_vec = p_vec >= tau
            tp = int(np.count_nonzero(pred_vec & y_vec))
            fp = int(np.count_nonzero(pred_vec & (~y_vec)))
            fn = int(np.count_nonzero((~pred_vec) & y_vec))
            f1s.append(compute_binary_metrics_from_counts(tp, fp, fn)["f1"])
        scores.append((tau, float(np.mean(f1s))))

    max_score = max(s for _, s in scores)
    tied = [t for t, s in scores if s >= max_score - 1e-12]
    min_dist = min(abs(t - 0.50) for t in tied)
    closest = [t for t in tied if abs(t - 0.50) <= min_dist + 1e-12]
    best_tau = min(closest)
    return float(best_tau), float(max_score)


class StreamingThresholdSweep:
    """Constant-RAM streaming equivalent to `select_threshold_oof` for large full-scene OOF folds.

    Uses exact threshold bin histograms (`O(num_tiles * grid_steps)` bytes) matching
    `select_threshold_oof`'s native-dtype comparison semantics without concatenating pixel arrays.
    """

    def __init__(
        self,
        *,
        grid_min: float = 0.05,
        grid_max: float = 0.95,
        grid_steps: int = 181,
        taus_override: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        if taus_override is not None:
            raw_arr = np.asarray(taus_override, dtype=np.float64).ravel()
            if raw_arr.size < 1:
                raise ValueError("taus_override must contain at least one threshold")
            self.taus = np.array([float(round(float(t), 10)) for t in raw_arr], dtype=np.float64)
            if self.taus.size > 1 and not np.all(np.diff(self.taus) > 0.0):
                raise ValueError("taus_override must be strictly ascending")
        else:
            if grid_steps < 1:
                raise ValueError(f"grid_steps must be >= 1, got {grid_steps}")
            if grid_min > grid_max:
                raise ValueError(f"grid_min ({grid_min}) must be <= grid_max ({grid_max})")
            raw_taus = np.linspace(grid_min, grid_max, grid_steps)
            self.taus = np.array([float(round(float(t), 10)) for t in raw_taus], dtype=np.float64)
        self._taus_by_dtype: dict[np.dtype, np.ndarray] = {
            np.dtype(np.float64): self.taus,
            np.dtype(np.float32): self.taus.astype(np.float32),
            np.dtype(np.float16): self.taus.astype(np.float16),
        }
        self.grid_steps = int(len(self.taus))
        self._pos_hist: dict[str, np.ndarray] = {}
        self._neg_hist: dict[str, np.ndarray] = {}

    def add_patch(
        self,
        tile_id: str,
        gt_mask: np.ndarray,
        prob_map: np.ndarray,
        valid_mask: np.ndarray,
    ) -> None:
        v = np.asarray(valid_mask, dtype=bool)
        gt_arr = np.asarray(gt_mask)
        prob_arr = np.asarray(prob_map)
        if v.ndim != 2 or gt_arr.shape != v.shape or prob_arr.shape != v.shape:
            raise ValueError(
                f"Expected matching 2D shapes in StreamingThresholdSweep for {tile_id}, "
                f"got {gt_arr.shape}, {prob_arr.shape}, {v.shape}"
            )
        if not v.any():
            return
        self.add_pixels(tile_id, gt_arr[v] > 0, prob_arr[v])

    def add_pixels(self, tile_id: str, y_bool: np.ndarray, p_valid: np.ndarray) -> None:
        y_vec = np.asarray(y_bool, dtype=bool).ravel()
        p_arr = np.asarray(p_valid).ravel()
        if y_vec.shape != p_arr.shape:
            raise ValueError(f"Shape mismatch in add_pixels for {tile_id}: {y_vec.shape} vs {p_arr.shape}")
        if p_arr.size == 0:
            return
        if not np.isfinite(p_arr).all():
            raise ValueError(f"Non-finite probability values detected on valid pixels for tile {tile_id}")

        # Match select_threshold_oof (`p_vec >= tau` under NumPy 2.x NEP 50 weak scalar rules):
        # compare float16/float32 against cast taus, and float64/other against float64 taus.
        if p_arr.dtype in self._taus_by_dtype:
            taus_cmp = self._taus_by_dtype[p_arr.dtype]
            p_cmp = p_arr
        else:
            taus_cmp = self.taus
            p_cmp = p_arr.astype(np.float64, copy=False)

        n_bins = self.grid_steps + 1
        if tile_id not in self._pos_hist:
            self._pos_hist[tile_id] = np.zeros(n_bins, dtype=np.int64)
            self._neg_hist[tile_id] = np.zeros(n_bins, dtype=np.int64)

        has_pos = bool(y_vec.any())
        ge_mask = p_cmp >= taus_cmp[0]
        if not ge_mask.any():
            if has_pos:
                n_pos = int(y_vec.sum())
                self._pos_hist[tile_id][0] += n_pos
                self._neg_hist[tile_id][0] += int(p_arr.size - n_pos)
            else:
                self._neg_hist[tile_id][0] += int(p_arr.size)
            return

        if has_pos:
            n_pos = int(y_vec.sum())
            pos_hi = y_vec & ge_mask
            n_pos_hi = int(pos_hi.sum())
            if n_pos > n_pos_hi:
                self._pos_hist[tile_id][0] += n_pos - n_pos_hi
            if n_pos_hi > 0:
                self._pos_hist[tile_id] += np.bincount(
                    np.searchsorted(taus_cmp, p_cmp[pos_hi], side="right"),
                    minlength=n_bins,
                )
        else:
            n_pos = 0

        neg_hi = (~y_vec) & ge_mask if has_pos else ge_mask
        n_neg = int(p_arr.size - n_pos)
        n_neg_hi = int(neg_hi.sum())
        if n_neg > n_neg_hi:
            self._neg_hist[tile_id][0] += n_neg - n_neg_hi
        if n_neg_hi > 0:
            self._neg_hist[tile_id] += np.bincount(
                np.searchsorted(taus_cmp, p_cmp[neg_hi], side="right"),
                minlength=n_bins,
            )

    def finalize(self) -> tuple[float, float]:
        pos_tiles = [tid for tid in sorted(self._pos_hist) if int(self._pos_hist[tid].sum()) > 0]
        if not pos_tiles:
            raise ValueError("Cannot tune threshold on a split with zero positive-fire scenes")

        macro_sum = np.zeros(self.grid_steps, dtype=np.float64)
        for tid in pos_tiles:
            ph = self._pos_hist[tid]
            nh = self._neg_hist[tid]
            total_pos = int(ph.sum())
            tp = np.cumsum(ph[::-1])[::-1][1:]
            fp = np.cumsum(nh[::-1])[::-1][1:]
            fn = total_pos - tp
            denom = 2 * tp + fp + fn
            f1_vec = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1), 1.0)
            macro_sum += f1_vec

        macro_f1 = macro_sum / float(len(pos_tiles))
        max_score = float(macro_f1.max())
        tied = [float(self.taus[i]) for i in range(self.grid_steps) if macro_f1[i] >= max_score - 1e-12]
        min_dist = min(abs(t - 0.50) for t in tied)
        closest = [t for t in tied if abs(t - 0.50) <= min_dist + 1e-12]
        best_tau = min(closest)
        return float(best_tau), float(max_score)

    def curve_summary(self) -> dict[str, Any]:
        """Return full threshold curves (scene-macro F1, micro P/R/F1, zero-fire FPR) across the grid."""
        pos_tiles = [tid for tid in sorted(self._pos_hist) if int(self._pos_hist[tid].sum()) > 0]
        if not pos_tiles:
            raise ValueError("Cannot compute threshold curve on a split with zero positive-fire scenes")
        zero_tiles = [tid for tid in sorted(self._pos_hist) if int(self._pos_hist[tid].sum()) == 0]

        macro_sum = np.zeros(self.grid_steps, dtype=np.float64)
        tp_tot = np.zeros(self.grid_steps, dtype=np.int64)
        fp_tot = np.zeros(self.grid_steps, dtype=np.int64)
        fn_tot = np.zeros(self.grid_steps, dtype=np.int64)

        for tid in pos_tiles:
            ph = self._pos_hist[tid]
            nh = self._neg_hist[tid]
            total_pos = int(ph.sum())
            tp = np.cumsum(ph[::-1])[::-1][1:]
            fp = np.cumsum(nh[::-1])[::-1][1:]
            fn = total_pos - tp
            denom = 2 * tp + fp + fn
            f1_vec = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1), 1.0)
            macro_sum += f1_vec
            tp_tot += tp
            fp_tot += fp
            fn_tot += fn

        zf_fp_tot = np.zeros(self.grid_steps, dtype=np.int64)
        zf_valid = 0
        for tid in zero_tiles:
            nh = self._neg_hist[tid]
            zf_valid += int(nh.sum())
            zf_fp = np.cumsum(nh[::-1])[::-1][1:]
            zf_fp_tot += zf_fp
            fp_tot += zf_fp

        macro_f1 = macro_sum / float(len(pos_tiles))
        max_score = float(macro_f1.max())
        tied = [float(self.taus[i]) for i in range(self.grid_steps) if macro_f1[i] >= max_score - 1e-12]
        min_dist = min(abs(t - 0.50) for t in tied)
        closest = [t for t in tied if abs(t - 0.50) <= min_dist + 1e-12]
        best_tau = float(min(closest))

        p_denom = tp_tot + fp_tot
        r_denom = tp_tot + fn_tot
        f1_denom = 2 * tp_tot + fp_tot + fn_tot
        micro_precision = np.where(p_denom > 0, tp_tot / np.maximum(p_denom, 1), 0.0)
        micro_recall = np.where(r_denom > 0, tp_tot / np.maximum(r_denom, 1), 0.0)
        micro_f1 = np.where(f1_denom > 0, (2.0 * tp_tot) / np.maximum(f1_denom, 1), 1.0)
        zf_fpr = (zf_fp_tot / float(zf_valid)) if zf_valid > 0 else None

        return {
            "taus": self.taus.tolist(),
            "scene_macro_f1": macro_f1.tolist(),
            "micro_precision": micro_precision.tolist(),
            "micro_recall": micro_recall.tolist(),
            "micro_f1": micro_f1.tolist(),
            "zero_fire_tile_fp_rate": zf_fpr.tolist() if zf_fpr is not None else None,
            "zero_fire_tile_valid_pixels": int(zf_valid),
            "positive_scene_count": len(pos_tiles),
            "zero_fire_scene_count": len(zero_tiles),
            "best_tau": best_tau,
            "best_scene_macro_f1": float(max_score),
        }


class StreamingLogitFloat16AP:
    """Bounded-RAM (~1 MB) streaming Average Precision via monotonic float16 logit histogramming."""

    def __init__(self, *, max_abs_logit: float = 64.0) -> None:
        self.max_abs_logit = float(max_abs_logit)
        self._pos_hist = np.zeros(65536, dtype=np.int64)
        self._neg_hist = np.zeros(65536, dtype=np.int64)

    def add_logits(self, y_bool: np.ndarray, logits: np.ndarray) -> None:
        y_vec = np.asarray(y_bool, dtype=bool).ravel()
        z_arr = np.asarray(logits, dtype=np.float32).ravel()
        if y_vec.shape != z_arr.shape:
            raise ValueError(f"Shape mismatch in StreamingLogitFloat16AP: {y_vec.shape} vs {z_arr.shape}")
        if z_arr.size == 0:
            return
        if not np.isfinite(z_arr).all():
            raise ValueError("Non-finite logits passed to StreamingLogitFloat16AP")

        z_f16 = np.clip(z_arr, -self.max_abs_logit, self.max_abs_logit).astype(np.float16)
        u = z_f16.view(np.uint16).copy()
        u[u == 0x8000] = 0x0000  # canonicalize -0.0 to +0.0
        is_neg = (u & np.uint16(0x8000)) != 0
        key = np.where(is_neg, (~u) & np.uint16(0xFFFF), u ^ np.uint16(0x8000)).astype(np.int64)

        if y_vec.any():
            self._pos_hist += np.bincount(key[y_vec], minlength=65536)
        neg_mask = ~y_vec
        if neg_mask.any():
            self._neg_hist += np.bincount(key[neg_mask], minlength=65536)

    def add_probs(self, y_bool: np.ndarray, probs: np.ndarray) -> None:
        p_arr = np.asarray(probs, dtype=np.float64).ravel()
        if not np.isfinite(p_arr).all():
            raise ValueError("Non-finite probabilities passed to StreamingLogitFloat16AP")
        p_clip = np.clip(p_arr, 1e-25, 1.0 - 1e-15)
        z = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
        self.add_logits(y_bool, z)

    def finalize(self) -> float | None:
        n_pos = int(self._pos_hist.sum())
        n_neg = int(self._neg_hist.sum())
        if n_pos == 0 or n_neg == 0:
            return None
        pos_idx = np.nonzero(self._pos_hist > 0)[0]
        tp_cum_desc = np.cumsum(self._pos_hist[::-1])[::-1]
        fp_cum_desc = np.cumsum(self._neg_hist[::-1])[::-1]
        tp_asc = tp_cum_desc[pos_idx][::-1].astype(np.float64)
        fp_asc = fp_cum_desc[pos_idx][::-1].astype(np.float64)
        recall_asc = tp_asc / float(n_pos)
        prec_asc = tp_asc / np.maximum(tp_asc + fp_asc, 1.0)
        recall_prev = np.r_[0.0, recall_asc[:-1]]
        return float(np.sum((recall_asc - recall_prev) * prec_asc))
