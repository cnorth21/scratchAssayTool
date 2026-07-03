#!/usr/bin/env python3

from pathlib import Path
import argparse
import re

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# Utilities
# =========================================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_gray(image_path: Path) -> np.ndarray:
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    return img


def moving_average_1d(arr: np.ndarray, window: int) -> np.ndarray:
    if window < 1:
        return arr.copy()
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(arr, kernel, mode="same")


def normalize_0_1(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if mx - mn < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn)


def contiguous_true_runs(mask_1d: np.ndarray):
    runs = []
    in_run = False
    start = 0
    for i, val in enumerate(mask_1d):
        if val and not in_run:
            start = i
            in_run = True
        elif not val and in_run:
            runs.append((start, i - 1))
            in_run = False
    if in_run:
        runs.append((start, len(mask_1d) - 1))
    return runs


def parse_filename_metadata(filename: str) -> dict:
    """
    Extract:
      - time_value from strings like 0H, 24h, 48 hr
      - field_id from strings like B01f00d4
      - group_id with time + field token removed
    """
    stem = Path(filename).stem

    meta = {
        "filename": filename,
        "stem": stem,
        "time_raw": None,
        "time_value": None,
        "time_unit": None,
        "field_id": None,
        "group_id": None,
    }

    time_match = re.search(r'(\d+)\s*(h|hr|hrs|hour|hours)\b', stem, flags=re.IGNORECASE)
    if time_match:
        meta["time_raw"] = time_match.group(0)
        meta["time_value"] = int(time_match.group(1))
        meta["time_unit"] = "h"

    field_match = re.search(r'(B\d{2}f\d{2}d\d+)', stem, flags=re.IGNORECASE)
    if field_match:
        meta["field_id"] = field_match.group(1)

    group_stem = stem
    group_stem = re.sub(r'(\d+)\s*(h|hr|hrs|hour|hours)\b', '', group_stem, flags=re.IGNORECASE)
    group_stem = re.sub(r'(B\d{2}f\d{2}d\d+)', '', group_stem, flags=re.IGNORECASE)
    group_stem = re.sub(r'[_\-\s]+', '_', group_stem).strip('_')
    meta["group_id"] = group_stem if group_stem else stem

    return meta


# =========================================================
# Preprocessing
# =========================================================

def preprocess(img: np.ndarray,
               blur_kernel: int = 5,
               background_kernel: int = 101,
               use_clahe: bool = True) -> np.ndarray:
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    if background_kernel % 2 == 0:
        background_kernel += 1

    blur = cv2.GaussianBlur(img, (blur_kernel, blur_kernel), 0)
    bg = cv2.GaussianBlur(blur, (background_kernel, background_kernel), 0)

    corrected = blur.astype(np.float32) - bg.astype(np.float32)
    corrected = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        corrected = clahe.apply(corrected)

    corrected = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX)
    return corrected


# =========================================================
# Feature maps
# =========================================================

def local_std_map(img: np.ndarray, window: int = 21) -> np.ndarray:
    img_f = img.astype(np.float32)
    mean = cv2.boxFilter(img_f, ddepth=-1, ksize=(window, window), normalize=True)
    mean_sq = cv2.boxFilter(img_f * img_f, ddepth=-1, ksize=(window, window), normalize=True)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return np.sqrt(var)


def gradient_map(img: np.ndarray) -> np.ndarray:
    img_f = img.astype(np.float32)
    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def residual_texture_map(img: np.ndarray, smooth_window: int = 9) -> np.ndarray:
    img_f = img.astype(np.float32)
    mean_small = cv2.boxFilter(img_f, ddepth=-1, ksize=(smooth_window, smooth_window), normalize=True)
    return np.abs(img_f - mean_small)


def build_feature_maps(img: np.ndarray,
                       std_window: int = 21,
                       residual_window: int = 9) -> dict:
    return {
        "std_map": local_std_map(img, std_window),
        "grad_map": gradient_map(img),
        "resid_map": residual_texture_map(img, residual_window),
    }


# =========================================================
# Time-0 ROI detection
# =========================================================

def compute_column_profiles_from_maps(feature_maps: dict) -> dict:
    return {
        "std_profile": feature_maps["std_map"].mean(axis=0),
        "grad_profile": feature_maps["grad_map"].mean(axis=0),
        "resid_profile": feature_maps["resid_map"].mean(axis=0),
    }


def build_corridor_score(column_profiles: dict, smooth_window: int = 31) -> dict:
    std_p = moving_average_1d(column_profiles["std_profile"], smooth_window)
    grad_p = moving_average_1d(column_profiles["grad_profile"], smooth_window)
    resid_p = moving_average_1d(column_profiles["resid_profile"], smooth_window)

    std_n = normalize_0_1(std_p)
    grad_n = normalize_0_1(grad_p)
    resid_n = normalize_0_1(resid_p)

    corridor_score = (
        0.45 * (1.0 - std_n) +
        0.35 * (1.0 - grad_n) +
        0.20 * (1.0 - resid_n)
    )

    return {
        "std_profile_smooth": std_p,
        "grad_profile_smooth": grad_p,
        "resid_profile_smooth": resid_p,
        "corridor_score": corridor_score,
    }


def choose_vertical_corridor(corridor_score: np.ndarray,
                             min_width: int,
                             max_width_fraction: float = 0.8) -> tuple[int, int, float]:
    n = len(corridor_score)
    max_width = max(min_width, int(n * max_width_fraction))
    center = n / 2.0

    thr = np.percentile(corridor_score, 75)
    candidate = corridor_score >= thr
    runs = contiguous_true_runs(candidate)

    valid = []
    for left, right in runs:
        width = right - left + 1
        if width < min_width or width > max_width:
            continue
        mean_score = float(corridor_score[left:right + 1].mean())
        band_center = (left + right) / 2.0
        centrality = 1.0 / (1.0 + abs(band_center - center))
        final_score = mean_score + 0.15 * centrality
        valid.append((left, right, final_score))

    if valid:
        valid.sort(key=lambda x: x[2], reverse=True)
        return valid[0]

    best_left, best_right, best_score = 0, min_width - 1, -np.inf
    csum = np.cumsum(np.r_[0.0, corridor_score])

    for width in range(min_width, min(max_width, n) + 1):
        means = (csum[width:] - csum[:-width]) / width
        for left, mean_score in enumerate(means):
            right = left + width - 1
            band_center = (left + right) / 2.0
            centrality = 1.0 / (1.0 + abs(band_center - center))
            final_score = float(mean_score + 0.15 * centrality)
            if final_score > best_score:
                best_score = final_score
                best_left = left
                best_right = right

    return best_left, best_right, float(best_score)


def detect_t0_corridor(processed_img: np.ndarray,
                       feature_maps: dict,
                       smooth_window: int = 31,
                       min_corridor_width: int = 20) -> dict:
    col_profiles = compute_column_profiles_from_maps(feature_maps)
    score_data = build_corridor_score(col_profiles, smooth_window=smooth_window)

    left, right, score = choose_vertical_corridor(
        score_data["corridor_score"],
        min_width=min_corridor_width,
        max_width_fraction=0.8
    )

    center = int(round((left + right) / 2.0))
    h, w = processed_img.shape
    mask = np.zeros((h, w), dtype=bool)
    mask[:, left:right + 1] = True

    return {
        "roi_left": int(left),
        "roi_right": int(right),
        "roi_center": int(center),
        "roi_width_px": int(right - left + 1),
        "roi_mask": mask,
        "t0_corridor_score": float(score),
    }


# =========================================================
# Build time-0 reference table
# =========================================================

def build_t0_reference_table(image_paths,
                             blur_kernel,
                             background_kernel,
                             std_window,
                             residual_window,
                             corridor_smooth_window,
                             min_corridor_width) -> pd.DataFrame:
    rows = []

    for image_path in image_paths:
        meta = parse_filename_metadata(image_path.name)
        if meta["time_value"] != 0:
            continue

        img = load_gray(image_path)
        proc = preprocess(
            img,
            blur_kernel=blur_kernel,
            background_kernel=background_kernel,
            use_clahe=True
        )
        fmap = build_feature_maps(proc, std_window=std_window, residual_window=residual_window)
        t0 = detect_t0_corridor(
            proc,
            fmap,
            smooth_window=corridor_smooth_window,
            min_corridor_width=min_corridor_width
        )

        rows.append({
            "filename": image_path.name,
            "field_id": meta["field_id"],
            "group_id": meta["group_id"],
            "t0_roi_left_px": t0["roi_left"],
            "t0_roi_right_px": t0["roi_right"],
            "t0_roi_center_px": t0["roi_center"],
            "t0_roi_width_px": t0["roi_width_px"],
        })

    return pd.DataFrame(rows)


def get_t0_reference(meta: dict,
                     t0_ref_df: pd.DataFrame) -> tuple[dict, str]:
    field_id = meta.get("field_id")
    group_id = meta.get("group_id")

    if field_id is not None and not t0_ref_df.empty:
        g = t0_ref_df[t0_ref_df["field_id"] == field_id]
        if not g.empty:
            row = g.iloc[0]
            return {
                "t0_left": int(row["t0_roi_left_px"]),
                "t0_right": int(row["t0_roi_right_px"]),
                "t0_center": int(row["t0_roi_center_px"]),
                "t0_width": int(row["t0_roi_width_px"]),
            }, "field_t0"

    if group_id is not None and not t0_ref_df.empty:
        g = t0_ref_df[t0_ref_df["group_id"] == group_id]
        if not g.empty:
            return {
                "t0_left": int(round(g["t0_roi_left_px"].median())),
                "t0_right": int(round(g["t0_roi_right_px"].median())),
                "t0_center": int(round(g["t0_roi_center_px"].median())),
                "t0_width": int(round(g["t0_roi_width_px"].median())),
            }, "group_t0_median"

    raise ValueError("No usable time-0 ROI reference found for this image.")


# =========================================================
# Left-side alignment
# =========================================================

def extract_left_context_patch(img: np.ndarray,
                               t0_left: int,
                               context_width: int,
                               margin_from_edge: int) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Extract a strip immediately LEFT of the time-0 wound edge.
    This is the reference patch used for alignment.
    """
    h, w = img.shape
    x1 = max(0, t0_left - margin_from_edge)
    x0 = max(0, x1 - context_width)

    if x1 <= x0:
        raise ValueError("Invalid left-context patch bounds.")

    patch = img[:, x0:x1]
    return patch, (x0, x1)


def estimate_horizontal_shift_by_template(t0_img: np.ndarray,
                                          later_img: np.ndarray,
                                          t0_left: int,
                                          search_radius: int = 100,
                                          context_width: int = 120,
                                          margin_from_edge: int = 10) -> dict:
    """
    Estimate x-shift using template matching on the left-side cell region
    adjacent to the wound.

    We:
    - extract a template from the time-0 image just left of the wound edge
    - search for the best match in the later image near the expected location
    - convert that to a horizontal shift estimate
    """
    h, w = t0_img.shape
    template, (tpl_x0, tpl_x1) = extract_left_context_patch(
        t0_img, t0_left=t0_left,
        context_width=context_width,
        margin_from_edge=margin_from_edge
    )

    search_x0 = max(0, tpl_x0 - search_radius)
    search_x1 = min(w, tpl_x1 + search_radius)

    search_img = later_img[:, search_x0:search_x1]

    if search_img.shape[1] < template.shape[1]:
        raise ValueError("Search window narrower than template.")

    result = cv2.matchTemplate(search_img, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    matched_x0 = search_x0 + max_loc[0]
    shift_x = matched_x0 - tpl_x0

    return {
        "shift_x": int(shift_x),
        "match_score": float(max_val),
        "template_x0": int(tpl_x0),
        "template_x1": int(tpl_x1),
        "search_x0": int(search_x0),
        "search_x1": int(search_x1),
        "matched_x0": int(matched_x0),
        "matched_x1": int(matched_x0 + template.shape[1]),
    }


def build_shifted_roi(img_shape: tuple[int, int],
                      t0_left: int,
                      t0_width: int,
                      shift_x: int) -> dict:
    h, w = img_shape

    left = t0_left + shift_x
    right = left + t0_width - 1

    if left < 0:
        left = 0
        right = min(w - 1, t0_width - 1)

    if right >= w:
        right = w - 1
        left = max(0, w - t0_width)

    mask = np.zeros((h, w), dtype=bool)
    mask[:, left:right + 1] = True

    return {
        "roi_left": int(left),
        "roi_right": int(right),
        "roi_center": int(round((left + right) / 2.0)),
        "roi_width_px": int(right - left + 1),
        "roi_mask": mask,
    }


# =========================================================
# Open-area segmentation within aligned ROI
# =========================================================

def otsu_threshold_from_values(vals_0_1: np.ndarray) -> float:
    vals_u8 = np.clip(vals_0_1 * 255.0, 0, 255).astype(np.uint8)
    thr_u8, _ = cv2.threshold(vals_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(thr_u8) / 255.0


def threshold_open_within_roi(img: np.ndarray,
                              feature_maps: dict,
                              roi_mask: np.ndarray,
                              threshold_mode: str = "hybrid",
                              percentile_value: float = 60.0,
                              bright_open: bool = None) -> dict:
    roi_idx = roi_mask.astype(bool)
    if roi_idx.sum() == 0:
        raise ValueError("ROI mask is empty.")

    std_vals = feature_maps["std_map"][roi_idx]
    grad_vals = feature_maps["grad_map"][roi_idx]
    resid_vals = feature_maps["resid_map"][roi_idx]
    inten_vals = img[roi_idx].astype(np.float32)

    std_n = normalize_0_1(std_vals)
    grad_n = normalize_0_1(grad_vals)
    resid_n = normalize_0_1(resid_vals)
    inten_n = normalize_0_1(inten_vals)

    if bright_open is None:
        low_texture = std_n < np.percentile(std_n, 30)
        high_texture = std_n > np.percentile(std_n, 70)
        if low_texture.sum() > 10 and high_texture.sum() > 10:
            bright_open = float(np.median(inten_n[low_texture])) >= float(np.median(inten_n[high_texture]))
        else:
            bright_open = True

    intensity_term = inten_n if bright_open else (1.0 - inten_n)

    open_score_vals = (
        0.40 * (1.0 - std_n) +
        0.30 * (1.0 - grad_n) +
        0.20 * (1.0 - resid_n) +
        0.10 * intensity_term
    )

    if threshold_mode == "percentile":
        thr = float(np.percentile(open_score_vals, percentile_value))
        thr_source = f"percentile_{percentile_value:g}"
    elif threshold_mode == "otsu":
        thr = otsu_threshold_from_values(open_score_vals)
        thr_source = "otsu"
    elif threshold_mode == "hybrid":
        thr_p = float(np.percentile(open_score_vals, percentile_value))
        thr_o = otsu_threshold_from_values(open_score_vals)
        thr = 0.5 * (thr_p + thr_o)
        thr_source = f"hybrid_p{percentile_value:g}_otsu"
    else:
        raise ValueError(f"Unknown threshold_mode: {threshold_mode}")

    open_binary_vals = open_score_vals >= thr

    open_score_map = np.zeros_like(img, dtype=np.float32)
    open_mask_raw = np.zeros_like(img, dtype=bool)
    open_score_map[roi_idx] = open_score_vals
    open_mask_raw[roi_idx] = open_binary_vals

    return {
        "open_score_map": open_score_map,
        "open_mask_raw": open_mask_raw,
        "bright_open": bool(bright_open),
        "open_threshold_value": float(thr),
        "open_threshold_source": thr_source,
    }


def clean_open_mask(open_mask: np.ndarray,
                    roi_mask: np.ndarray,
                    min_object_size: int = 100,
                    close_kernel: int = 5,
                    open_kernel: int = 3) -> np.ndarray:
    mask_u8 = (open_mask.astype(np.uint8) * 255)

    if open_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k)

    if close_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    cleaned = np.zeros_like(mask_u8)

    for lab in range(1, num_labels):
        area = stats[lab, cv2.CC_STAT_AREA]
        if area >= min_object_size:
            cleaned[labels == lab] = 255

    return (cleaned > 0) & roi_mask


def build_masks(img: np.ndarray,
                feature_maps: dict,
                roi_data: dict,
                threshold_mode: str,
                percentile_value: float,
                min_open_object_size: int,
                morph_close: int,
                morph_open: int) -> dict:
    thresh_data = threshold_open_within_roi(
        img=img,
        feature_maps=feature_maps,
        roi_mask=roi_data["roi_mask"],
        threshold_mode=threshold_mode,
        percentile_value=percentile_value,
        bright_open=None
    )

    open_mask = clean_open_mask(
        open_mask=thresh_data["open_mask_raw"],
        roi_mask=roi_data["roi_mask"],
        min_object_size=min_open_object_size,
        close_kernel=morph_close,
        open_kernel=morph_open
    )

    occupied_mask = roi_data["roi_mask"] & (~open_mask)

    return {
        "open_mask": open_mask,
        "occupied_mask": occupied_mask,
        "open_score_map": thresh_data["open_score_map"],
        "bright_open": thresh_data["bright_open"],
        "open_threshold_value": thresh_data["open_threshold_value"],
        "open_threshold_source": thresh_data["open_threshold_source"],
    }


# =========================================================
# Measurements
# =========================================================

def row_open_widths(open_mask: np.ndarray) -> np.ndarray:
    h, _ = open_mask.shape
    widths = np.zeros(h, dtype=int)
    for y in range(h):
        xs = np.where(open_mask[y])[0]
        if len(xs) > 1:
            widths[y] = int(xs[-1] - xs[0] + 1)
    return widths


def measure_masks(open_mask: np.ndarray,
                  occupied_mask: np.ndarray,
                  roi_mask: np.ndarray) -> dict:
    open_area = int(open_mask.sum())
    occupied_area = int(occupied_mask.sum())
    roi_area = int(roi_mask.sum())

    row_widths = row_open_widths(open_mask)
    open_rows = row_widths > 0

    if open_area > 0:
        ys, xs = np.where(open_mask)
        xmin, xmax = int(xs.min()), int(xs.max())
        ymin, ymax = int(ys.min()), int(ys.max())
    else:
        xmin = xmax = ymin = ymax = np.nan

    return {
        "residual_open_area_px": open_area,
        "occupied_area_in_roi_px": occupied_area,
        "analysis_roi_area_px": roi_area,
        "open_fraction_of_roi": (open_area / roi_area) if roi_area > 0 else np.nan,
        "occupied_fraction_of_roi": (occupied_area / roi_area) if roi_area > 0 else np.nan,
        "mean_open_width_px": float(np.mean(row_widths[row_widths > 0])) if np.any(row_widths > 0) else 0.0,
        "median_open_width_px": float(np.median(row_widths[row_widths > 0])) if np.any(row_widths > 0) else 0.0,
        "max_open_width_px": float(np.max(row_widths)) if len(row_widths) else 0.0,
        "fraction_open_rows": float(np.mean(open_rows)) if len(open_rows) else 0.0,
        "percent_rows_closed": 100.0 * (1.0 - float(np.mean(open_rows))) if len(open_rows) else 100.0,
        "bbox_xmin": xmin,
        "bbox_xmax": xmax,
        "bbox_ymin": ymin,
        "bbox_ymax": ymax,
    }


def qc_flags(open_mask: np.ndarray,
             roi_mask: np.ndarray,
             image_shape: tuple[int, int]) -> dict:
    _, w = image_shape
    open_area = int(open_mask.sum())
    roi_area = int(roi_mask.sum())

    if roi_area == 0:
        return {
            "flag_empty_roi": True,
            "flag_empty_open_mask": True,
            "flag_open_touches_left_border": False,
            "flag_open_touches_right_border": False,
            "flag_nearly_closed": False,
        }

    if open_area == 0:
        return {
            "flag_empty_roi": False,
            "flag_empty_open_mask": True,
            "flag_open_touches_left_border": False,
            "flag_open_touches_right_border": False,
            "flag_nearly_closed": True,
        }

    ys, xs = np.where(open_mask)
    touches_left = xs.min() == 0
    touches_right = xs.max() == w - 1
    nearly_closed = (open_area / roi_area) < 0.05

    return {
        "flag_empty_roi": False,
        "flag_empty_open_mask": False,
        "flag_open_touches_left_border": bool(touches_left),
        "flag_open_touches_right_border": bool(touches_right),
        "flag_nearly_closed": bool(nearly_closed),
    }


# =========================================================
# Closure metrics
# =========================================================

def add_closure_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["reference_open_area_px"] = np.nan
    df["reference_type"] = None
    df["percent_closure"] = np.nan

    if "time_value" not in df.columns or "residual_open_area_px" not in df.columns:
        return df

    if "field_id" in df.columns:
        for field_id, g in df.groupby("field_id", dropna=True):
            g0 = g[g["time_value"] == 0]
            if not g0.empty:
                ref = float(g0["residual_open_area_px"].median())
                if ref > 0:
                    idx = g.index
                    df.loc[idx, "reference_open_area_px"] = ref
                    df.loc[idx, "reference_type"] = "field_t0_open_area"
                    df.loc[idx, "percent_closure"] = 100.0 * (
                        1.0 - df.loc[idx, "residual_open_area_px"] / ref
                    )

    if "group_id" in df.columns:
        for group_id, g in df.groupby("group_id", dropna=True):
            missing_idx = g[g["reference_open_area_px"].isna()].index
            if len(missing_idx) == 0:
                continue
            g0 = g[g["time_value"] == 0]
            if not g0.empty:
                ref = float(g0["residual_open_area_px"].median())
                if ref > 0:
                    df.loc[missing_idx, "reference_open_area_px"] = ref
                    df.loc[missing_idx, "reference_type"] = "group_t0_open_area_median"
                    df.loc[missing_idx, "percent_closure"] = 100.0 * (
                        1.0 - df.loc[missing_idx, "residual_open_area_px"] / ref
                    )

    return df


# =========================================================
# Output
# =========================================================

def save_mask(mask: np.ndarray, out_path: Path) -> None:
    cv2.imwrite(str(out_path), (mask.astype(np.uint8) * 255))


def save_overlay(original: np.ndarray,
                 roi_mask: np.ndarray,
                 open_mask: np.ndarray,
                 out_path: Path) -> None:
    overlay = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

    roi_u8 = roi_mask.astype(np.uint8)
    contours, _ = cv2.findContours(roi_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), 1)

    open_u8 = open_mask.astype(np.uint8)
    contours, _ = cv2.findContours(open_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 1)

    overlay[open_mask] = (0.4 * overlay[open_mask] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(str(out_path), overlay)


def save_debug_panel(original: np.ndarray,
                     processed: np.ndarray,
                     roi_data: dict,
                     align_data: dict,
                     feature_maps: dict,
                     mask_data: dict,
                     out_path: Path,
                     title: str = "") -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    axes[0, 0].imshow(original, cmap="gray")
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(processed, cmap="gray")
    axes[0, 1].set_title("Processed")
    axes[0, 1].axis("off")

    overlay = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
    overlay[mask_data["open_mask"]] = [255, 0, 0]
    axes[0, 2].imshow(overlay)
    axes[0, 2].axvline(roi_data["roi_left"], color="cyan", linewidth=1)
    axes[0, 2].axvline(roi_data["roi_right"], color="cyan", linewidth=1)
    axes[0, 2].set_title("Aligned Fixed ROI + Residual Open Area")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(feature_maps["std_map"], cmap="magma")
    axes[1, 0].set_title("Local Std Map")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(mask_data["open_score_map"], cmap="viridis")
    axes[1, 1].set_title(f"Open Score Map ({mask_data['open_threshold_source']})")
    axes[1, 1].axis("off")

    align_vis = np.zeros_like(processed, dtype=np.uint8)
    x0 = align_data["template_x0"]
    x1 = align_data["template_x1"]
    mx0 = align_data["matched_x0"]
    mx1 = align_data["matched_x1"]
    align_vis[:, x0:x1] = 128
    align_vis[:, mx0:mx1] = 255
    axes[1, 2].imshow(align_vis, cmap="gray")
    axes[1, 2].set_title(
        f"Left-side alignment\nshift={align_data['shift_x']} px, score={align_data['match_score']:.3f}"
    )
    axes[1, 2].axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Analyze one image
# =========================================================

def analyze_image(image_path: Path,
                  t0_ref_df: pd.DataFrame,
                  t0_image_map: dict,
                  mask_dir: Path,
                  overlay_dir: Path,
                  debug_dir: Path,
                  blur_kernel: int,
                  background_kernel: int,
                  std_window: int,
                  residual_window: int,
                  threshold_mode: str,
                  percentile_value: float,
                  min_open_object_size: int,
                  morph_close: int,
                  morph_open: int,
                  align_search_radius: int,
                  align_context_width: int,
                  align_margin_from_edge: int) -> dict:
    original = load_gray(image_path)
    processed = preprocess(
        original,
        blur_kernel=blur_kernel,
        background_kernel=background_kernel,
        use_clahe=True
    )

    feature_maps = build_feature_maps(
        processed,
        std_window=std_window,
        residual_window=residual_window
    )

    meta = parse_filename_metadata(image_path.name)
    t0_ref, t0_ref_source = get_t0_reference(meta, t0_ref_df)

    # Load corresponding/fallback t0 image for alignment
    if t0_ref_source == "field_t0" and meta.get("field_id") in t0_image_map:
        t0_img_proc = t0_image_map[meta["field_id"]]
        align_image_source = "field_t0"
    else:
        group_id = meta.get("group_id")
        if group_id in t0_image_map:
            t0_img_proc = t0_image_map[group_id]
            align_image_source = "group_t0_first"
        else:
            raise ValueError("No usable time-0 reference image found for alignment.")

    align_data = estimate_horizontal_shift_by_template(
        t0_img=t0_img_proc,
        later_img=processed,
        t0_left=t0_ref["t0_left"],
        search_radius=align_search_radius,
        context_width=align_context_width,
        margin_from_edge=align_margin_from_edge
    )

    roi_data = build_shifted_roi(
        img_shape=processed.shape,
        t0_left=t0_ref["t0_left"],
        t0_width=t0_ref["t0_width"],
        shift_x=align_data["shift_x"]
    )

    mask_data = build_masks(
        img=processed,
        feature_maps=feature_maps,
        roi_data=roi_data,
        threshold_mode=threshold_mode,
        percentile_value=percentile_value,
        min_open_object_size=min_open_object_size,
        morph_close=morph_close,
        morph_open=morph_open
    )

    open_mask = mask_data["open_mask"]
    occupied_mask = roi_data["roi_mask"] & (~open_mask)

    save_mask(open_mask, mask_dir / f"{image_path.stem}_open_mask.png")
    save_overlay(
        original=original,
        roi_mask=roi_data["roi_mask"],
        open_mask=open_mask,
        out_path=overlay_dir / f"{image_path.stem}_overlay.png"
    )
    save_debug_panel(
        original=original,
        processed=processed,
        roi_data=roi_data,
        align_data=align_data,
        feature_maps=feature_maps,
        mask_data=mask_data,
        out_path=debug_dir / f"{image_path.stem}_debug.png",
        title=image_path.name
    )

    metrics = measure_masks(open_mask, occupied_mask, roi_data["roi_mask"])
    flags = qc_flags(open_mask, roi_data["roi_mask"], original.shape)

    return {
        **meta,
        **metrics,
        **flags,
        "image_height_px": int(original.shape[0]),
        "image_width_px": int(original.shape[1]),
        "t0_reference_source": t0_ref_source,
        "alignment_image_source": align_image_source,
        "alignment_shift_x_px": int(align_data["shift_x"]),
        "alignment_match_score": float(align_data["match_score"]),
        "analysis_roi_left_px": int(roi_data["roi_left"]),
        "analysis_roi_right_px": int(roi_data["roi_right"]),
        "analysis_roi_center_px": int(roi_data["roi_center"]),
        "analysis_roi_width_px": int(roi_data["roi_width_px"]),
        "bright_open_assumption": bool(mask_data["bright_open"]),
        "open_threshold_value": float(mask_data["open_threshold_value"]),
        "open_threshold_source": mask_data["open_threshold_source"],
    }


# =========================================================
# Build t0 processed-image map for alignment
# =========================================================

def build_t0_image_map(image_paths,
                       blur_kernel,
                       background_kernel) -> dict:
    """
    Stores processed time-0 images by:
    - exact field_id
    - first image per group_id
    """
    field_map = {}
    group_map = {}

    for image_path in image_paths:
        meta = parse_filename_metadata(image_path.name)
        if meta["time_value"] != 0:
            continue

        img = load_gray(image_path)
        proc = preprocess(
            img,
            blur_kernel=blur_kernel,
            background_kernel=background_kernel,
            use_clahe=True
        )

        if meta.get("field_id") is not None and meta["field_id"] not in field_map:
            field_map[meta["field_id"]] = proc

        if meta.get("group_id") is not None and meta["group_id"] not in group_map:
            group_map[meta["group_id"]] = proc

    merged = {}
    merged.update(group_map)
    merged.update(field_map)
    return merged


# =========================================================
# Folder analysis
# =========================================================

def analyze_folder(input_dir: Path,
                   output_dir: Path,
                   blur_kernel: int,
                   background_kernel: int,
                   std_window: int,
                   residual_window: int,
                   corridor_smooth_window: int,
                   min_corridor_width: int,
                   threshold_mode: str,
                   percentile_value: float,
                   min_open_object_size: int,
                   morph_close: int,
                   morph_open: int,
                   align_search_radius: int,
                   align_context_width: int,
                   align_margin_from_edge: int) -> pd.DataFrame:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    mask_dir = output_dir / "masks"
    overlay_dir = output_dir / "overlays"
    debug_dir = output_dir / "debug"

    ensure_dir(output_dir)
    ensure_dir(mask_dir)
    ensure_dir(overlay_dir)
    ensure_dir(debug_dir)

    image_paths = []
    for ext in ["*.tif", "*.TIF", "*.tiff", "*.TIFF", "*.png", "*.jpg", "*.jpeg"]:
        image_paths.extend(sorted(input_dir.glob(ext)))

    if not image_paths:
        raise ValueError(f"No images found in {input_dir}")

    t0_ref_df = build_t0_reference_table(
        image_paths=image_paths,
        blur_kernel=blur_kernel,
        background_kernel=background_kernel,
        std_window=std_window,
        residual_window=residual_window,
        corridor_smooth_window=corridor_smooth_window,
        min_corridor_width=min_corridor_width
    )

    if t0_ref_df.empty:
        raise ValueError("No time-0 images found.")

    t0_image_map = build_t0_image_map(
        image_paths=image_paths,
        blur_kernel=blur_kernel,
        background_kernel=background_kernel
    )

    results = []

    for image_path in image_paths:
        print(f"Analyzing: {image_path.name}")
        try:
            row = analyze_image(
                image_path=image_path,
                t0_ref_df=t0_ref_df,
                t0_image_map=t0_image_map,
                mask_dir=mask_dir,
                overlay_dir=overlay_dir,
                debug_dir=debug_dir,
                blur_kernel=blur_kernel,
                background_kernel=background_kernel,
                std_window=std_window,
                residual_window=residual_window,
                threshold_mode=threshold_mode,
                percentile_value=percentile_value,
                min_open_object_size=min_open_object_size,
                morph_close=morph_close,
                morph_open=morph_open,
                align_search_radius=align_search_radius,
                align_context_width=align_context_width,
                align_margin_from_edge=align_margin_from_edge
            )
            print(
                f"  -> open_area={row['residual_open_area_px']} | "
                f"shift={row['alignment_shift_x_px']} px | "
                f"roi_left={row['analysis_roi_left_px']} | "
                f"roi_right={row['analysis_roi_right_px']}"
            )
            results.append(row)
        except Exception as e:
            print(f"  !! Failed on {image_path.name}: {e}")
            meta = parse_filename_metadata(image_path.name)
            results.append({
                **meta,
                "error": str(e)
            })

    df = pd.DataFrame(results)
    df = add_closure_metrics(df)

    out_csv = output_dir / "scratch_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved results to: {out_csv}")

    return df


# =========================================================
# CLI
# =========================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description="Time-0 fixed-width wound analysis with left-side alignment."
    )
    parser.add_argument("--input", required=True, help="Input image folder")
    parser.add_argument("--output", required=True, help="Output results folder")

    parser.add_argument("--blur-kernel", type=int, default=5)
    parser.add_argument("--background-kernel", type=int, default=101)
    parser.add_argument("--std-window", type=int, default=21)
    parser.add_argument("--residual-window", type=int, default=9)

    parser.add_argument("--corridor-smooth-window", type=int, default=31)
    parser.add_argument("--min-corridor-width", type=int, default=20)

    parser.add_argument("--threshold-mode", choices=["percentile", "otsu", "hybrid"], default="hybrid")
    parser.add_argument("--percentile-value", type=float, default=60.0)
    parser.add_argument("--min-open-object-size", type=int, default=100)
    parser.add_argument("--morph-close", type=int, default=5)
    parser.add_argument("--morph-open", type=int, default=3)

    parser.add_argument("--align-search-radius", type=int, default=120)
    parser.add_argument("--align-context-width", type=int, default=120)
    parser.add_argument("--align-margin-from-edge", type=int, default=10)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    df = analyze_folder(
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        blur_kernel=args.blur_kernel,
        background_kernel=args.background_kernel,
        std_window=args.std_window,
        residual_window=args.residual_window,
        corridor_smooth_window=args.corridor_smooth_window,
        min_corridor_width=args.min_corridor_width,
        threshold_mode=args.threshold_mode,
        percentile_value=args.percentile_value,
        min_open_object_size=args.min_open_object_size,
        morph_close=args.morph_close,
        morph_open=args.morph_open,
        align_search_radius=args.align_search_radius,
        align_context_width=args.align_context_width,
        align_margin_from_edge=args.align_margin_from_edge,
    )

    with pd.option_context("display.max_columns", None, "display.width", 260):
        print("\nPreview:")
        print(df.head())


if __name__ == "__main__":
    main()
