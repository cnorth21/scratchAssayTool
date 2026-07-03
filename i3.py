#!/usr/bin/env python3

from pathlib import Path
import argparse
import re

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# General utilities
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
    arr = arr.astype(float)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if mx - mn < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - mn) / (mx - mn)


def parse_filename_metadata(filename: str) -> dict:
    stem = Path(filename).stem
    meta = {
        "filename": filename,
        "stem": stem,
        "time_raw": None,
        "time_value": None,
        "time_unit": None,
        "field_id": None,
    }

    time_match = re.search(r'(\d+)\s*(h|hr|hrs|hour|hours)\b', stem, flags=re.IGNORECASE)
    if time_match:
        meta["time_raw"] = time_match.group(0)
        meta["time_value"] = int(time_match.group(1))
        meta["time_unit"] = "h"

    field_match = re.search(r'(B\d{2}f\d{2}d\d+)', stem, flags=re.IGNORECASE)
    if field_match:
        meta["field_id"] = field_match.group(1)

    return meta


# =========================================================
# Preprocessing
# =========================================================

def preprocess(img: np.ndarray,
               blur_kernel: int = 5,
               background_kernel: int = 101) -> np.ndarray:
    """
    Conservative preprocessing:
    - mild blur
    - background correction via large Gaussian blur subtraction
    - normalize to 0..255
    """
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    if background_kernel % 2 == 0:
        background_kernel += 1

    blur = cv2.GaussianBlur(img, (blur_kernel, blur_kernel), 0)
    bg = cv2.GaussianBlur(blur, (background_kernel, background_kernel), 0)

    # signed correction, then shift/normalize
    corrected = blur.astype(np.float32) - bg.astype(np.float32)
    corrected = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX)
    return corrected.astype(np.uint8)


# =========================================================
# Global wound localization
# =========================================================

def compute_column_profiles(img: np.ndarray) -> dict:
    """
    For vertical wounds, collapse image into per-column signals.
    Wound columns tend to be smoother / lower texture than cell-covered columns.
    """
    img_f = img.astype(np.float32)

    mean_profile = img_f.mean(axis=0)
    std_profile = img_f.std(axis=0)

    sobelx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)
    gradmag = np.sqrt(sobelx**2 + sobely**2)
    grad_profile = gradmag.mean(axis=0)

    row_diff = np.abs(np.diff(img_f, axis=0))
    row_diff_profile = row_diff.mean(axis=0)

    return {
        "mean_profile": mean_profile,
        "std_profile": std_profile,
        "grad_profile": grad_profile,
        "row_diff_profile": row_diff_profile,
    }


def build_wound_score(profiles: dict, smooth_window: int = 31) -> dict:
    mean_profile = moving_average_1d(profiles["mean_profile"], smooth_window)
    std_profile = moving_average_1d(profiles["std_profile"], smooth_window)
    grad_profile = moving_average_1d(profiles["grad_profile"], smooth_window)
    row_diff_profile = moving_average_1d(profiles["row_diff_profile"], smooth_window)

    mean_n = normalize_0_1(mean_profile)
    std_n = normalize_0_1(std_profile)
    grad_n = normalize_0_1(grad_profile)
    rowdiff_n = normalize_0_1(row_diff_profile)

    # Wound-likelihood score
    wound_score = (
        0.45 * (1.0 - std_n) +
        0.35 * (1.0 - grad_n) +
        0.20 * (1.0 - rowdiff_n)
    )

    return {
        "mean_profile_smooth": mean_profile,
        "std_profile_smooth": std_profile,
        "grad_profile_smooth": grad_profile,
        "row_diff_profile_smooth": row_diff_profile,
        "wound_score": wound_score,
    }


def choose_vertical_band(wound_score: np.ndarray,
                         min_band_width: int,
                         max_band_fraction: float = 0.8) -> tuple[int, int, float]:
    n = len(wound_score)
    max_band_width = max(min_band_width, int(n * max_band_fraction))

    thresh = np.percentile(wound_score, 75)
    candidate = wound_score >= thresh

    runs = []
    in_run = False
    start = 0
    for i, val in enumerate(candidate):
        if val and not in_run:
            start = i
            in_run = True
        elif not val and in_run:
            runs.append((start, i - 1))
            in_run = False
    if in_run:
        runs.append((start, n - 1))

    valid_runs = []
    center = n / 2.0
    for left, right in runs:
        width = right - left + 1
        if width < min_band_width or width > max_band_width:
            continue
        mean_score = float(wound_score[left:right + 1].mean())
        band_center = (left + right) / 2.0
        centrality = 1.0 / (1.0 + abs(band_center - center))
        final_score = mean_score + 0.15 * centrality
        valid_runs.append((left, right, final_score))

    if valid_runs:
        valid_runs.sort(key=lambda x: x[2], reverse=True)
        return valid_runs[0]

    # fallback
    best_left = 0
    best_right = min_band_width - 1
    best_score = -np.inf
    csum = np.cumsum(np.r_[0.0, wound_score])

    for width in range(min_band_width, min(max_band_width, n) + 1):
        window_means = (csum[width:] - csum[:-width]) / width
        for left, mean_score in enumerate(window_means):
            right = left + width - 1
            band_center = (left + right) / 2.0
            centrality = 1.0 / (1.0 + abs(band_center - center))
            final_score = float(mean_score + 0.15 * centrality)
            if final_score > best_score:
                best_score = final_score
                best_left = left
                best_right = right

    return best_left, best_right, float(best_score)


def detect_global_wound_band(img: np.ndarray,
                             smooth_window: int = 31,
                             min_band_width: int = 20) -> dict:
    profiles = compute_column_profiles(img)
    score_data = build_wound_score(profiles, smooth_window=smooth_window)

    left, right, band_score = choose_vertical_band(
        score_data["wound_score"],
        min_band_width=min_band_width,
        max_band_fraction=0.8
    )

    center = int(round((left + right) / 2.0))
    width = int(right - left + 1)

    return {
        "left_edge": int(left),
        "right_edge": int(right),
        "center_x": int(center),
        "band_width_px": width,
        "band_score": float(band_score),
        **profiles,
        **score_data,
    }


# =========================================================
# Row-wise front tracking
# =========================================================

def local_profile_features(row: np.ndarray,
                           small_window: int = 9,
                           large_window: int = 31) -> dict:
    """
    Build a 'cellness' signal across one row.
    Cell-covered regions usually show more local variation than the wound.
    """
    row = row.astype(np.float32)

    # local mean
    mean_small = moving_average_1d(row, small_window)
    mean_large = moving_average_1d(row, large_window)

    # local contrast / residual
    residual = np.abs(row - mean_small)
    residual_smooth = moving_average_1d(residual, small_window)

    # gradient magnitude across x
    grad = np.abs(np.gradient(row))
    grad_smooth = moving_average_1d(grad, small_window)

    # local texture proxy
    texture = 0.6 * residual_smooth + 0.4 * grad_smooth

    texture_n = normalize_0_1(texture)
    row_n = normalize_0_1(row)
    bandpass_n = normalize_0_1(np.abs(mean_small - mean_large))

    # "cellness" = more structure / texture
    cellness = 0.55 * texture_n + 0.30 * bandpass_n + 0.15 * row_n

    return {
        "cellness": cellness,
        "texture": texture,
        "grad_smooth": grad_smooth,
    }


def contiguous_true_runs(mask_1d: np.ndarray) -> list[tuple[int, int]]:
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


def find_fronts_in_row(row: np.ndarray,
                       center_x: int,
                       expected_left: int,
                       expected_right: int,
                       search_margin: int = 80,
                       smooth_small: int = 9,
                       smooth_large: int = 31,
                       min_cell_run: int = 8) -> dict:
    """
    Detect left and right cell fronts for a single row.

    Logic:
    - Build row-wise cellness signal.
    - Threshold cellness into likely cell-covered pixels.
    - Search left side near expected region for the last substantial cell run.
    - Search right side near expected region for the first substantial cell run.
    """
    n = len(row)
    feats = local_profile_features(row, smooth_small, smooth_large)
    cellness = feats["cellness"]

    # adaptive threshold
    thr = np.percentile(cellness, 55)
    cell_mask = cellness >= thr

    # smooth mask
    cell_mask_u8 = cell_mask.astype(np.uint8) * 255
    cell_mask_u8 = cv2.medianBlur(cell_mask_u8, 5)
    cell_mask = cell_mask_u8 > 0

    left0 = max(0, expected_left - search_margin)
    left1 = min(n - 1, center_x + search_margin // 2)
    right0 = max(0, center_x - search_margin // 2)
    right1 = min(n - 1, expected_right + search_margin)

    left_segment = cell_mask[left0:left1 + 1]
    right_segment = cell_mask[right0:right1 + 1]

    left_runs = contiguous_true_runs(left_segment)
    right_runs = contiguous_true_runs(right_segment)

    left_front = None
    right_front = None

    # left front = rightmost end of a substantial run on left side
    left_candidates = []
    for s, e in left_runs:
        width = e - s + 1
        if width >= min_cell_run:
            abs_s = left0 + s
            abs_e = left0 + e
            left_candidates.append((abs_s, abs_e))
    if left_candidates:
        left_front = max(c[1] for c in left_candidates)

    # right front = leftmost start of a substantial run on right side
    right_candidates = []
    for s, e in right_runs:
        width = e - s + 1
        if width >= min_cell_run:
            abs_s = right0 + s
            abs_e = right0 + e
            right_candidates.append((abs_s, abs_e))
    if right_candidates:
        right_front = min(c[0] for c in right_candidates)

    # fallback if thresholding weak
    if left_front is None:
        window = cellness[left0:left1 + 1]
        if len(window) > 0:
            # pick strongest cellness peak closest to expected_left
            idx = int(np.argmax(window))
            left_front = left0 + idx

    if right_front is None:
        window = cellness[right0:right1 + 1]
        if len(window) > 0:
            idx = int(np.argmax(window))
            right_front = right0 + idx

    # sanity
    if left_front is None:
        left_front = expected_left
    if right_front is None:
        right_front = expected_right

    if right_front <= left_front:
        # closed on this row
        return {
            "left_front": int(left_front),
            "right_front": int(right_front),
            "is_open": False,
            "gap_width": 0,
            "cellness": cellness,
            "cell_mask": cell_mask,
        }

    return {
        "left_front": int(left_front),
        "right_front": int(right_front),
        "is_open": True,
        "gap_width": int(right_front - left_front - 1),
        "cellness": cellness,
        "cell_mask": cell_mask,
    }


def track_rowwise_fronts(img: np.ndarray,
                         global_left: int,
                         global_right: int,
                         center_x: int,
                         row_step: int = 1,
                         search_margin: int = 80,
                         min_cell_run: int = 8,
                         temporal_smooth_window: int = 21) -> dict:
    """
    Track left/right fronts row by row and build irregular wound mask.
    """
    h, w = img.shape
    rows = np.arange(0, h, row_step)

    lefts = []
    rights = []
    gaps = []
    opens = []

    # initialize with global band edges
    expected_left = global_left
    expected_right = global_right

    row_debug_profiles = {}

    for y in rows:
        row = img[y, :]
        res = find_fronts_in_row(
            row=row,
            center_x=center_x,
            expected_left=expected_left,
            expected_right=expected_right,
            search_margin=search_margin,
            smooth_small=9,
            smooth_large=31,
            min_cell_run=min_cell_run
        )

        lefts.append(res["left_front"])
        rights.append(res["right_front"])
        gaps.append(res["gap_width"])
        opens.append(res["is_open"])

        row_debug_profiles[int(y)] = {
            "cellness": res["cellness"],
            "cell_mask": res["cell_mask"],
            "left_front": res["left_front"],
            "right_front": res["right_front"],
            "is_open": res["is_open"],
        }

        # smooth continuation prior
        expected_left = res["left_front"]
        expected_right = res["right_front"]

    lefts = np.array(lefts, dtype=float)
    rights = np.array(rights, dtype=float)
    gaps = np.array(gaps, dtype=float)
    opens = np.array(opens, dtype=bool)

    # smooth fronts across neighboring rows for stability
    lefts_s = moving_average_1d(lefts, temporal_smooth_window)
    rights_s = moving_average_1d(rights, temporal_smooth_window)

    lefts_s = np.clip(np.round(lefts_s).astype(int), 0, w - 1)
    rights_s = np.clip(np.round(rights_s).astype(int), 0, w - 1)

    # build full-resolution mask
    mask = np.zeros((h, w), dtype=bool)
    row_widths = np.zeros(h, dtype=int)
    row_open = np.zeros(h, dtype=bool)

    for idx, y in enumerate(rows):
        lf = int(lefts_s[idx])
        rf = int(rights_s[idx])

        if rf > lf + 1:
            mask[y, lf + 1:rf] = True
            row_widths[y] = rf - lf - 1
            row_open[y] = True
        else:
            row_widths[y] = 0
            row_open[y] = False

    # fill intermediate rows if row_step > 1
    if row_step > 1:
        for i in range(len(rows) - 1):
            y0, y1 = rows[i], rows[i + 1]
            lf0, lf1 = lefts_s[i], lefts_s[i + 1]
            rf0, rf1 = rights_s[i], rights_s[i + 1]
            for y in range(y0 + 1, y1):
                alpha = (y - y0) / (y1 - y0)
                lf = int(round((1 - alpha) * lf0 + alpha * lf1))
                rf = int(round((1 - alpha) * rf0 + alpha * rf1))
                if rf > lf + 1:
                    mask[y, lf + 1:rf] = True
                    row_widths[y] = rf - lf - 1
                    row_open[y] = True

        # extend final sampled row to bottom if needed
        last_y = rows[-1]
        if last_y < h - 1:
            lf = lefts_s[-1]
            rf = rights_s[-1]
            for y in range(last_y + 1, h):
                if rf > lf + 1:
                    mask[y, lf + 1:rf] = True
                    row_widths[y] = rf - lf - 1
                    row_open[y] = True

    return {
        "mask": mask,
        "left_fronts_sampled": lefts_s,
        "right_fronts_sampled": rights_s,
        "sampled_rows": rows,
        "row_widths_px": row_widths,
        "row_open": row_open,
        "row_debug_profiles": row_debug_profiles,
    }


# =========================================================
# Measurements and QC
# =========================================================

def measure_mask(mask: np.ndarray, row_widths_px: np.ndarray, row_open: np.ndarray) -> dict:
    area = int(mask.sum())

    if area == 0:
        return {
            "wound_area_px": 0,
            "orientation": "vertical",
            "mean_width_px": 0.0,
            "median_width_px": 0.0,
            "min_width_px": 0.0,
            "max_width_px": 0.0,
            "fraction_open_rows": 0.0,
            "percent_rows_closed": 100.0,
            "open_rows_n": 0,
            "bbox_xmin": np.nan,
            "bbox_xmax": np.nan,
            "bbox_ymin": np.nan,
            "bbox_ymax": np.nan,
        }

    ys, xs = np.where(mask)
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())

    open_widths = row_widths_px[row_widths_px > 0]
    fraction_open_rows = float(np.mean(row_open)) if len(row_open) else 0.0
    percent_rows_closed = 100.0 * (1.0 - fraction_open_rows)

    return {
        "wound_area_px": area,
        "orientation": "vertical",
        "mean_width_px": float(np.mean(open_widths)) if len(open_widths) else 0.0,
        "median_width_px": float(np.median(open_widths)) if len(open_widths) else 0.0,
        "min_width_px": float(np.min(open_widths)) if len(open_widths) else 0.0,
        "max_width_px": float(np.max(open_widths)) if len(open_widths) else 0.0,
        "fraction_open_rows": fraction_open_rows,
        "percent_rows_closed": percent_rows_closed,
        "open_rows_n": int(np.sum(row_open)),
        "bbox_xmin": xmin,
        "bbox_xmax": xmax,
        "bbox_ymin": ymin,
        "bbox_ymax": ymax,
    }


def qc_flags(mask: np.ndarray, img_shape: tuple[int, int], row_widths_px: np.ndarray) -> dict:
    h, w = img_shape
    area = int(mask.sum())

    if area == 0:
        return {
            "flag_empty_mask": True,
            "flag_small_area": True,
            "flag_touches_left_border": False,
            "flag_touches_right_border": False,
            "flag_nearly_closed": True,
        }

    ys, xs = np.where(mask)
    touches_left = xs.min() == 0
    touches_right = xs.max() == w - 1
    small_area = area < 200
    nearly_closed = np.mean(row_widths_px > 0) < 0.1

    return {
        "flag_empty_mask": False,
        "flag_small_area": bool(small_area),
        "flag_touches_left_border": bool(touches_left),
        "flag_touches_right_border": bool(touches_right),
        "flag_nearly_closed": bool(nearly_closed),
    }


# =========================================================
# Output saving
# =========================================================

def save_mask(mask: np.ndarray, out_path: Path) -> None:
    mask_img = (mask.astype(np.uint8) * 255)
    cv2.imwrite(str(out_path), mask_img)


def save_overlay(original: np.ndarray,
                 mask: np.ndarray,
                 sampled_rows: np.ndarray,
                 left_fronts: np.ndarray,
                 right_fronts: np.ndarray,
                 out_path: Path) -> None:
    overlay = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

    # red contour of wound
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 1)

    # row-wise fronts
    for y, lf, rf in zip(sampled_rows, left_fronts, right_fronts):
        cv2.circle(overlay, (int(lf), int(y)), 1, (0, 255, 0), -1)
        cv2.circle(overlay, (int(rf), int(y)), 1, (255, 255, 0), -1)

    cv2.imwrite(str(out_path), overlay)


def save_debug_panel(original: np.ndarray,
                     processed: np.ndarray,
                     global_band: dict,
                     tracking: dict,
                     out_path: Path,
                     title: str = "") -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    axes[0, 0].imshow(original, cmap="gray")
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(processed, cmap="gray")
    axes[0, 1].set_title("Processed")
    axes[0, 1].axis("off")

    overlay = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
    overlay[tracking["mask"]] = [255, 0, 0]
    axes[0, 2].imshow(overlay)
    axes[0, 2].plot(tracking["left_fronts_sampled"], tracking["sampled_rows"], color="lime", linewidth=1)
    axes[0, 2].plot(tracking["right_fronts_sampled"], tracking["sampled_rows"], color="cyan", linewidth=1)
    axes[0, 2].invert_yaxis()
    axes[0, 2].set_title("Tracked Fronts / Mask")
    axes[0, 2].axis("off")

    x = np.arange(len(global_band["wound_score"]))
    axes[1, 0].plot(x, global_band["mean_profile_smooth"], label="Mean")
    axes[1, 0].axvline(global_band["left_edge"], color="lime", linewidth=1)
    axes[1, 0].axvline(global_band["right_edge"], color="cyan", linewidth=1)
    axes[1, 0].set_title("Global Mean Profile")

    axes[1, 1].plot(x, global_band["std_profile_smooth"], label="Std")
    axes[1, 1].plot(x, global_band["grad_profile_smooth"], label="Grad")
    axes[1, 1].plot(x, global_band["row_diff_profile_smooth"], label="RowDiff")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].axvline(global_band["left_edge"], color="lime", linewidth=1)
    axes[1, 1].axvline(global_band["right_edge"], color="cyan", linewidth=1)
    axes[1, 1].set_title("Global Texture Profiles")

    axes[1, 2].plot(x, global_band["wound_score"], label="Wound score")
    axes[1, 2].axvline(global_band["left_edge"], color="lime", linewidth=1)
    axes[1, 2].axvline(global_band["right_edge"], color="cyan", linewidth=1)
    axes[1, 2].set_title("Global Wound Score")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Main analysis
# =========================================================

def analyze_image(image_path: Path,
                  mask_dir: Path,
                  overlay_dir: Path,
                  debug_dir: Path,
                  blur_kernel: int,
                  background_kernel: int,
                  smooth_window: int,
                  min_band_width: int,
                  row_step: int,
                  search_margin: int,
                  min_cell_run: int,
                  front_smooth_window: int) -> dict:
    original = load_gray(image_path)
    processed = preprocess(
        original,
        blur_kernel=blur_kernel,
        background_kernel=background_kernel
    )

    global_band = detect_global_wound_band(
        processed,
        smooth_window=smooth_window,
        min_band_width=min_band_width
    )

    tracking = track_rowwise_fronts(
        img=processed,
        global_left=global_band["left_edge"],
        global_right=global_band["right_edge"],
        center_x=global_band["center_x"],
        row_step=row_step,
        search_margin=search_margin,
        min_cell_run=min_cell_run,
        temporal_smooth_window=front_smooth_window
    )

    mask = tracking["mask"]

    save_mask(mask, mask_dir / f"{image_path.stem}_mask.png")
    save_overlay(
        original=original,
        mask=mask,
        sampled_rows=tracking["sampled_rows"],
        left_fronts=tracking["left_fronts_sampled"],
        right_fronts=tracking["right_fronts_sampled"],
        out_path=overlay_dir / f"{image_path.stem}_overlay.png"
    )
    save_debug_panel(
        original=original,
        processed=processed,
        global_band=global_band,
        tracking=tracking,
        out_path=debug_dir / f"{image_path.stem}_debug.png",
        title=image_path.name
    )

    meta = parse_filename_metadata(image_path.name)
    metrics = measure_mask(mask, tracking["row_widths_px"], tracking["row_open"])
    flags = qc_flags(mask, original.shape, tracking["row_widths_px"])

    result = {
        **meta,
        **metrics,
        **flags,
        "image_height_px": int(original.shape[0]),
        "image_width_px": int(original.shape[1]),
        "global_left_edge_px": int(global_band["left_edge"]),
        "global_right_edge_px": int(global_band["right_edge"]),
        "global_center_x_px": int(global_band["center_x"]),
        "global_band_width_px": int(global_band["band_width_px"]),
        "global_band_score": float(global_band["band_score"]),
    }
    return result


def add_percent_closure(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "time_value" not in df.columns or "wound_area_px" not in df.columns:
        return df

    df["baseline_area_px"] = np.nan
    df["percent_closure"] = np.nan

    if "field_id" in df.columns and df["field_id"].notna().any():
        group_key = df["field_id"].fillna(df["stem"])
    else:
        group_key = df["stem"]

    df["_group_key"] = group_key

    for _, g in df.groupby("_group_key"):
        g = g.dropna(subset=["time_value", "wound_area_px"]).sort_values("time_value")
        if g.empty:
            continue

        baseline_area = g.iloc[0]["wound_area_px"]
        if pd.isna(baseline_area) or baseline_area == 0:
            continue

        idx = g.index
        df.loc[idx, "baseline_area_px"] = baseline_area
        df.loc[idx, "percent_closure"] = 100.0 * (
            1.0 - df.loc[idx, "wound_area_px"] / baseline_area
        )

    df.drop(columns=["_group_key"], inplace=True)
    return df


def analyze_folder(input_dir: Path,
                   output_dir: Path,
                   blur_kernel: int,
                   background_kernel: int,
                   smooth_window: int,
                   min_band_width: int,
                   row_step: int,
                   search_margin: int,
                   min_cell_run: int,
                   front_smooth_window: int) -> pd.DataFrame:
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
                smooth_window=smooth_window,
                min_band_width=min_band_width,
                row_step=row_step,
                search_margin=search_margin,
                min_cell_run=min_cell_run,
                front_smooth_window=front_smooth_window
            )
            print(
                f"  -> area={row['wound_area_px']} | "
                f"mean_width={row['mean_width_px']:.1f} | "
                f"open_rows={row['open_rows_n']}"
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
    df = add_percent_closure(df)

    out_csv = output_dir / "scratch_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved results to: {out_csv}")
    return df


# =========================================================
# CLI
# =========================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description="Row-wise front tracking for vertical scratch/wound assay images."
    )
    parser.add_argument("--input", required=True, help="Input image folder")
    parser.add_argument("--output", required=True, help="Output folder")
    parser.add_argument("--blur-kernel", type=int, default=5, help="Small Gaussian blur kernel")
    parser.add_argument("--background-kernel", type=int, default=101, help="Large Gaussian background kernel")
    parser.add_argument("--smooth-window", type=int, default=31, help="Global column profile smoothing window")
    parser.add_argument("--min-band-width", type=int, default=20, help="Minimum expected global wound width (px)")
    parser.add_argument("--row-step", type=int, default=2, help="Sample every Nth row")
    parser.add_argument("--search-margin", type=int, default=80, help="Horizontal search margin around expected fronts")
    parser.add_argument("--min-cell-run", type=int, default=8, help="Minimum contiguous cell-like run length")
    parser.add_argument("--front-smooth-window", type=int, default=21, help="Smooth left/right fronts across rows")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    df = analyze_folder(
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        blur_kernel=args.blur_kernel,
        background_kernel=args.background_kernel,
        smooth_window=args.smooth_window,
        min_band_width=args.min_band_width,
        row_step=args.row_step,
        search_margin=args.search_margin,
        min_cell_run=args.min_cell_run,
        front_smooth_window=args.front_smooth_window
    )

    with pd.option_context("display.max_columns", None, "display.width", 220):
        print("\nPreview:")
        print(df.head())


if __name__ == "__main__":
    main()
