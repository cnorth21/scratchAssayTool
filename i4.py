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


def robust_zscore(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    if mad < 1e-12:
        return np.zeros_like(arr)
    return 0.6745 * (arr - med) / mad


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

    # time
    time_match = re.search(r'(\d+)\s*(h|hr|hrs|hour|hours)\b', stem, flags=re.IGNORECASE)
    if time_match:
        meta["time_raw"] = time_match.group(0)
        meta["time_value"] = int(time_match.group(1))
        meta["time_unit"] = "h"

    # field-like token
    field_match = re.search(r'(B\d{2}f\d{2}d\d+)', stem, flags=re.IGNORECASE)
    if field_match:
        meta["field_id"] = field_match.group(1)

    # group id = filename with time token removed
    group_stem = re.sub(r'(\d+)\s*(h|hr|hrs|hour|hours)\b', '', stem, flags=re.IGNORECASE).strip()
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
    """
    Robust preprocessing for phase/brightfield-like images:
    - mild blur
    - large-scale background subtraction
    - CLAHE optional
    - normalize 0..255
    """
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
    std_map = local_std_map(img, std_window)
    grad_map = gradient_map(img)
    resid_map = residual_texture_map(img, residual_window)

    return {
        "std_map": std_map,
        "grad_map": grad_map,
        "resid_map": resid_map,
    }


# =========================================================
# Global corridor detection
# =========================================================

def compute_column_profiles_from_maps(feature_maps: dict) -> dict:
    std_profile = feature_maps["std_map"].mean(axis=0)
    grad_profile = feature_maps["grad_map"].mean(axis=0)
    resid_profile = feature_maps["resid_map"].mean(axis=0)
    return {
        "std_profile": std_profile,
        "grad_profile": grad_profile,
        "resid_profile": resid_profile,
    }


def build_corridor_score(column_profiles: dict, smooth_window: int = 31) -> dict:
    std_p = moving_average_1d(column_profiles["std_profile"], smooth_window)
    grad_p = moving_average_1d(column_profiles["grad_profile"], smooth_window)
    resid_p = moving_average_1d(column_profiles["resid_profile"], smooth_window)

    std_n = normalize_0_1(std_p)
    grad_n = normalize_0_1(grad_p)
    resid_n = normalize_0_1(resid_p)

    # low texture = likely wound corridor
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

    # sliding fallback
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


def detect_vertical_corridor(img: np.ndarray,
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
    mask = np.zeros_like(img, dtype=bool)
    mask[:, left:right + 1] = True

    return {
        "corridor_left": int(left),
        "corridor_right": int(right),
        "corridor_width_px": int(right - left + 1),
        "corridor_score_value": float(score),
        "corridor_mask": mask,
        **col_profiles,
        **score_data,
    }


# =========================================================
# Open-area segmentation inside corridor
# =========================================================

def threshold_open_within_corridor(img: np.ndarray,
                                   feature_maps: dict,
                                   corridor_mask: np.ndarray,
                                   bright_open: bool = None) -> dict:
    """
    Segment open/background vs cell-covered within corridor.

    Open wound generally has lower texture / lower gradient.
    Intensity may vary by microscope, so we combine texture strongly and
    use intensity more weakly and adaptively.
    """
    corridor_idx = corridor_mask.astype(bool)
    if corridor_idx.sum() == 0:
        raise ValueError("Corridor mask is empty.")

    std_vals = feature_maps["std_map"][corridor_idx]
    grad_vals = feature_maps["grad_map"][corridor_idx]
    resid_vals = feature_maps["resid_map"][corridor_idx]
    inten_vals = img[corridor_idx].astype(np.float32)

    std_n = normalize_0_1(std_vals)
    grad_n = normalize_0_1(grad_vals)
    resid_n = normalize_0_1(resid_vals)
    inten_n = normalize_0_1(inten_vals)

    # infer whether open region is brighter or darker than textured regions
    if bright_open is None:
        low_texture = (std_n < np.percentile(std_n, 30))
        high_texture = (std_n > np.percentile(std_n, 70))
        if low_texture.sum() > 10 and high_texture.sum() > 10:
            bright_open = float(np.median(inten_n[low_texture])) >= float(np.median(inten_n[high_texture]))
        else:
            bright_open = True

    intensity_term = inten_n if bright_open else (1.0 - inten_n)

    # open-likelihood
    open_score_vals = (
        0.40 * (1.0 - std_n) +
        0.30 * (1.0 - grad_n) +
        0.20 * (1.0 - resid_n) +
        0.10 * intensity_term
    )

    # adaptive threshold inside corridor
    thr = np.percentile(open_score_vals, 60)
    open_binary_vals = open_score_vals >= thr

    open_score_map = np.zeros_like(img, dtype=np.float32)
    open_mask = np.zeros_like(img, dtype=bool)

    open_score_map[corridor_idx] = open_score_vals
    open_mask[corridor_idx] = open_binary_vals

    return {
        "open_score_map": open_score_map,
        "open_mask_raw": open_mask,
        "bright_open": bool(bright_open),
    }


def clean_open_mask(open_mask: np.ndarray,
                    corridor_mask: np.ndarray,
                    min_object_size: int = 100,
                    close_kernel: int = 5,
                    open_kernel: int = 3) -> np.ndarray:
    """
    Morphological cleanup for residual open area.
    """
    mask_u8 = (open_mask.astype(np.uint8) * 255)

    if open_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k)

    if close_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)

    # connected component filtering
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    cleaned = np.zeros_like(mask_u8)

    for lab in range(1, num_labels):
        area = stats[lab, cv2.CC_STAT_AREA]
        if area >= min_object_size:
            cleaned[labels == lab] = 255

    cleaned = (cleaned > 0) & corridor_mask
    return cleaned


def build_masks(img: np.ndarray,
                feature_maps: dict,
                corridor_data: dict,
                min_open_object_size: int = 100,
                morph_close: int = 5,
                morph_open: int = 3) -> dict:
    thresh_data = threshold_open_within_corridor(
        img=img,
        feature_maps=feature_maps,
        corridor_mask=corridor_data["corridor_mask"],
        bright_open=None
    )

    open_mask = clean_open_mask(
        open_mask=thresh_data["open_mask_raw"],
        corridor_mask=corridor_data["corridor_mask"],
        min_object_size=min_open_object_size,
        close_kernel=morph_close,
        open_kernel=morph_open
    )

    occupied_mask = corridor_data["corridor_mask"] & (~open_mask)

    return {
        "open_mask": open_mask,
        "occupied_mask": occupied_mask,
        "open_score_map": thresh_data["open_score_map"],
        "bright_open": thresh_data["bright_open"],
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
        else:
            widths[y] = 0
    return widths


def measure_masks(open_mask: np.ndarray,
                  occupied_mask: np.ndarray,
                  corridor_mask: np.ndarray) -> dict:
    open_area = int(open_mask.sum())
    occupied_area = int(occupied_mask.sum())
    corridor_area = int(corridor_mask.sum())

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
        "occupied_area_in_corridor_px": occupied_area,
        "corridor_area_px": corridor_area,
        "open_fraction_of_corridor": (open_area / corridor_area) if corridor_area > 0 else np.nan,
        "occupied_fraction_of_corridor": (occupied_area / corridor_area) if corridor_area > 0 else np.nan,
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
             corridor_mask: np.ndarray,
             image_shape: tuple[int, int]) -> dict:
    h, w = image_shape
    open_area = int(open_mask.sum())
    corridor_area = int(corridor_mask.sum())

    if corridor_area == 0:
        return {
            "flag_empty_corridor": True,
            "flag_empty_open_mask": True,
            "flag_open_touches_left_border": False,
            "flag_open_touches_right_border": False,
            "flag_nearly_closed": False,
        }

    if open_area == 0:
        return {
            "flag_empty_corridor": False,
            "flag_empty_open_mask": True,
            "flag_open_touches_left_border": False,
            "flag_open_touches_right_border": False,
            "flag_nearly_closed": True,
        }

    ys, xs = np.where(open_mask)
    touches_left = xs.min() == 0
    touches_right = xs.max() == w - 1
    nearly_closed = (open_area / corridor_area) < 0.05

    return {
        "flag_empty_corridor": False,
        "flag_empty_open_mask": False,
        "flag_open_touches_left_border": bool(touches_left),
        "flag_open_touches_right_border": bool(touches_right),
        "flag_nearly_closed": bool(nearly_closed),
    }


# =========================================================
# Closure normalization
# =========================================================

def add_closure_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute closure metrics using the best available reference:
    1. Same field_id at time 0, if present
    2. Otherwise median time-0 residual open area within same group_id
    3. Otherwise leave closure columns NaN
    """
    df = df.copy()
    df["reference_open_area_px"] = np.nan
    df["reference_type"] = None
    df["percent_closure"] = np.nan

    if "time_value" not in df.columns or "residual_open_area_px" not in df.columns:
        return df

    # same-field reference
    if "field_id" in df.columns:
        for field_id, g in df.groupby("field_id", dropna=True):
            g0 = g[g["time_value"] == 0]
            if not g0.empty:
                ref = float(g0["residual_open_area_px"].median())
                idx = g.index
                if ref > 0:
                    df.loc[idx, "reference_open_area_px"] = ref
                    df.loc[idx, "reference_type"] = "field_t0"
                    df.loc[idx, "percent_closure"] = 100.0 * (
                        1.0 - df.loc[idx, "residual_open_area_px"] / ref
                    )

    # fill missing using group-level reference
    if "group_id" in df.columns:
        missing = df["reference_open_area_px"].isna()
        for group_id, g in df.groupby("group_id", dropna=True):
            idx_all = g.index
            idx_missing = [i for i in idx_all if pd.isna(df.loc[i, "reference_open_area_px"])]
            if not idx_missing:
                continue

            g0 = g[g["time_value"] == 0]
            if not g0.empty:
                ref = float(g0["residual_open_area_px"].median())
                if ref > 0:
                    df.loc[idx_missing, "reference_open_area_px"] = ref
                    df.loc[idx_missing, "reference_type"] = "group_t0_median"
                    df.loc[idx_missing, "percent_closure"] = 100.0 * (
                        1.0 - df.loc[idx_missing, "residual_open_area_px"] / ref
                    )

    return df


# =========================================================
# Output saving
# =========================================================

def save_mask(mask: np.ndarray, out_path: Path) -> None:
    cv2.imwrite(str(out_path), (mask.astype(np.uint8) * 255))


def save_overlay(original: np.ndarray,
                 corridor_mask: np.ndarray,
                 open_mask: np.ndarray,
                 out_path: Path) -> None:
    overlay = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

    # corridor contour in blue
    corridor_u8 = corridor_mask.astype(np.uint8)
    contours, _ = cv2.findContours(corridor_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), 1)

    # residual open mask contour in red
    open_u8 = open_mask.astype(np.uint8)
    contours, _ = cv2.findContours(open_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 1)

    # tint open area
    overlay[open_mask] = (0.4 * overlay[open_mask] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)

    cv2.imwrite(str(out_path), overlay)


def save_debug_panel(original: np.ndarray,
                     processed: np.ndarray,
                     feature_maps: dict,
                     corridor_data: dict,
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
    axes[0, 2].axvline(corridor_data["corridor_left"], color="cyan", linewidth=1)
    axes[0, 2].axvline(corridor_data["corridor_right"], color="cyan", linewidth=1)
    axes[0, 2].set_title("Residual Open Area")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(feature_maps["std_map"], cmap="magma")
    axes[1, 0].set_title("Local Std Map")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(mask_data["open_score_map"], cmap="viridis")
    axes[1, 1].set_title("Open Score Map")
    axes[1, 1].axis("off")

    x = np.arange(len(corridor_data["corridor_score"]))
    axes[1, 2].plot(x, corridor_data["std_profile_smooth"], label="Std")
    axes[1, 2].plot(x, corridor_data["grad_profile_smooth"], label="Grad")
    axes[1, 2].plot(x, corridor_data["resid_profile_smooth"], label="Resid")
    axes[1, 2].plot(x, corridor_data["corridor_score"], label="CorridorScore", linewidth=2)
    axes[1, 2].axvline(corridor_data["corridor_left"], color="cyan", linewidth=1)
    axes[1, 2].axvline(corridor_data["corridor_right"], color="cyan", linewidth=1)
    axes[1, 2].legend(fontsize=8)
    axes[1, 2].set_title("Column Profiles / Corridor Score")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Main image analysis
# =========================================================

def analyze_image(image_path: Path,
                  mask_dir: Path,
                  overlay_dir: Path,
                  debug_dir: Path,
                  blur_kernel: int,
                  background_kernel: int,
                  std_window: int,
                  residual_window: int,
                  corridor_smooth_window: int,
                  min_corridor_width: int,
                  min_open_object_size: int,
                  morph_close: int,
                  morph_open: int) -> dict:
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

    corridor_data = detect_vertical_corridor(
        processed,
        feature_maps=feature_maps,
        smooth_window=corridor_smooth_window,
        min_corridor_width=min_corridor_width
    )

    mask_data = build_masks(
        img=processed,
        feature_maps=feature_maps,
        corridor_data=corridor_data,
        min_open_object_size=min_open_object_size,
        morph_close=morph_close,
        morph_open=morph_open
    )

    open_mask = mask_data["open_mask"]
    occupied_mask = mask_data["occupied_mask"]
    corridor_mask = corridor_data["corridor_mask"]

    save_mask(open_mask, mask_dir / f"{image_path.stem}_open_mask.png")
    save_overlay(
        original=original,
        corridor_mask=corridor_mask,
        open_mask=open_mask,
        out_path=overlay_dir / f"{image_path.stem}_overlay.png"
    )
    save_debug_panel(
        original=original,
        processed=processed,
        feature_maps=feature_maps,
        corridor_data=corridor_data,
        mask_data=mask_data,
        out_path=debug_dir / f"{image_path.stem}_debug.png",
        title=image_path.name
    )

    meta = parse_filename_metadata(image_path.name)
    metrics = measure_masks(open_mask, occupied_mask, corridor_mask)
    flags = qc_flags(open_mask, corridor_mask, original.shape)

    return {
        **meta,
        **metrics,
        **flags,
        "image_height_px": int(original.shape[0]),
        "image_width_px": int(original.shape[1]),
        "corridor_left_px": int(corridor_data["corridor_left"]),
        "corridor_right_px": int(corridor_data["corridor_right"]),
        "corridor_width_px": int(corridor_data["corridor_width_px"]),
        "corridor_score_value": float(corridor_data["corridor_score_value"]),
        "bright_open_assumption": bool(mask_data["bright_open"]),
    }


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
                   min_open_object_size: int,
                   morph_close: int,
                   morph_open: int) -> pd.DataFrame:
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

    results = []

    for image_path in image_paths:
        print(f"Analyzing: {image_path.name}")
        try:
            row = analyze_image(
                image_path=image_path,
                mask_dir=mask_dir,
                overlay_dir=overlay_dir,
                debug_dir=debug_dir,
                blur_kernel=blur_kernel,
                background_kernel=background_kernel,
                std_window=std_window,
                residual_window=residual_window,
                corridor_smooth_window=corridor_smooth_window,
                min_corridor_width=min_corridor_width,
                min_open_object_size=min_open_object_size,
                morph_close=morph_close,
                morph_open=morph_open
            )
            print(
                f"  -> open_area={row['residual_open_area_px']} | "
                f"corridor_area={row['corridor_area_px']} | "
                f"open_fraction={row['open_fraction_of_corridor']:.3f}"
            )
            results.append(row)
        except Exception as e:
            print(f"  !! Failed on {image_path.name}: {e}")
            results.append({
                "filename": image_path.name,
                "stem": image_path.stem,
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
        description="Area-based wound assay analysis for vertical scratch images."
    )
    parser.add_argument("--input", required=True, help="Input image folder")
    parser.add_argument("--output", required=True, help="Output results folder")
    parser.add_argument("--blur-kernel", type=int, default=5, help="Small Gaussian blur kernel")
    parser.add_argument("--background-kernel", type=int, default=101, help="Large Gaussian background kernel")
    parser.add_argument("--std-window", type=int, default=21, help="Window for local std map")
    parser.add_argument("--residual-window", type=int, default=9, help="Window for residual texture map")
    parser.add_argument("--corridor-smooth-window", type=int, default=31, help="Smoothing window for corridor profiles")
    parser.add_argument("--min-corridor-width", type=int, default=20, help="Minimum expected wound corridor width")
    parser.add_argument("--min-open-object-size", type=int, default=100, help="Minimum residual open object size")
    parser.add_argument("--morph-close", type=int, default=5, help="Morphological closing kernel")
    parser.add_argument("--morph-open", type=int, default=3, help="Morphological opening kernel")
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
        min_open_object_size=args.min_open_object_size,
        morph_close=args.morph_close,
        morph_open=args.morph_open,
    )

    with pd.option_context("display.max_columns", None, "display.width", 220):
        print("\nPreview:")
        print(df.head())


if __name__ == "__main__":
    main()
