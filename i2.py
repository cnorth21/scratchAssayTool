#!/usr/bin/env python3

from pathlib import Path
import argparse
import re

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Utilities
# -----------------------------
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
    mn = arr.min()
    mx = arr.max()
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


# -----------------------------
# Preprocessing
# -----------------------------
def preprocess(img: np.ndarray,
               blur_kernel: int = 5,
               background_kernel: int = 101) -> np.ndarray:
    """
    Preprocess grayscale image:
    - mild Gaussian blur
    - background correction via large blur subtraction
    - normalization to 0-255 uint8
    """
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    if background_kernel % 2 == 0:
        background_kernel += 1

    blur = cv2.GaussianBlur(img, (blur_kernel, blur_kernel), 0)

    # Background correction
    bg = cv2.GaussianBlur(blur, (background_kernel, background_kernel), 0)
    corrected = cv2.subtract(blur, bg)

    norm = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX)
    return norm


# -----------------------------
# Vertical wound detection
# -----------------------------
def compute_column_profiles(img: np.ndarray) -> dict:
    """
    Build 1D signals across columns.
    For vertical scratches, the wound should span top-to-bottom and usually
    have lower local texture / variation than cell-covered columns.

    We compute:
    - mean intensity per column
    - std intensity per column
    - Sobel edge magnitude per column
    - row-to-row variation per column
    """
    img_f = img.astype(np.float32)

    mean_profile = img_f.mean(axis=0)
    std_profile = img_f.std(axis=0)

    sobelx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)
    gradmag = np.sqrt(sobelx ** 2 + sobely ** 2)
    grad_profile = gradmag.mean(axis=0)

    # Variation down each column
    row_diff = np.abs(np.diff(img_f, axis=0))
    row_diff_profile = row_diff.mean(axis=0)

    return {
        "mean_profile": mean_profile,
        "std_profile": std_profile,
        "grad_profile": grad_profile,
        "row_diff_profile": row_diff_profile,
    }


def build_wound_score(profiles: dict, smooth_window: int = 31) -> dict:
    """
    Higher score => more likely wound column.

    Because cells tend to produce more texture and variation,
    wound columns often have:
    - lower std
    - lower gradient magnitude
    - lower row-to-row variation

    We combine these into a wound-likelihood score.
    """
    mean_profile = moving_average_1d(profiles["mean_profile"], smooth_window)
    std_profile = moving_average_1d(profiles["std_profile"], smooth_window)
    grad_profile = moving_average_1d(profiles["grad_profile"], smooth_window)
    row_diff_profile = moving_average_1d(profiles["row_diff_profile"], smooth_window)

    mean_n = normalize_0_1(mean_profile)
    std_n = normalize_0_1(std_profile)
    grad_n = normalize_0_1(grad_profile)
    rowdiff_n = normalize_0_1(row_diff_profile)

    # Main signal: low texture / low structure means likely wound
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
    """
    Find the contiguous band of columns with the highest average wound score.

    We threshold columns by percentile, then evaluate contiguous runs.
    If that fails, fall back to the highest-scoring central band.
    """
    n = len(wound_score)
    max_band_width = max(min_band_width, int(n * max_band_fraction))

    # First pass: threshold by percentile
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
        if width < min_band_width:
            continue
        if width > max_band_width:
            continue
        mean_score = float(wound_score[left:right + 1].mean())
        band_center = (left + right) / 2.0
        centrality = 1.0 / (1.0 + abs(band_center - center))
        final_score = mean_score + 0.15 * centrality
        valid_runs.append((left, right, final_score))

    if valid_runs:
        valid_runs.sort(key=lambda x: x[2], reverse=True)
        left, right, score = valid_runs[0]
        return left, right, score

    # Fallback: sliding window search
    best_left = 0
    best_right = min_band_width - 1
    best_score = -np.inf

    for width in range(min_band_width, min(max_band_width, n) + 1):
        csum = np.cumsum(np.r_[0.0, wound_score])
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


def refine_edges_with_local_minima(std_profile: np.ndarray,
                                   initial_left: int,
                                   initial_right: int,
                                   search_radius: int = 20) -> tuple[int, int]:
    """
    Optional refinement:
    search near initial boundaries for local minima in texture profile.
    """
    n = len(std_profile)

    left0 = max(0, initial_left - search_radius)
    left1 = min(n - 1, initial_left + search_radius)
    right0 = max(0, initial_right - search_radius)
    right1 = min(n - 1, initial_right + search_radius)

    left_slice = std_profile[left0:left1 + 1]
    right_slice = std_profile[right0:right1 + 1]

    if len(left_slice) > 0:
        left_refined = left0 + int(np.argmin(left_slice))
    else:
        left_refined = initial_left

    if len(right_slice) > 0:
        right_refined = right0 + int(np.argmin(right_slice))
    else:
        right_refined = initial_right

    if right_refined <= left_refined:
        return initial_left, initial_right

    return left_refined, right_refined


def detect_vertical_wound(img: np.ndarray,
                          smooth_window: int = 31,
                          min_band_width: int = 20,
                          refine_edges: bool = True) -> dict:
    profiles = compute_column_profiles(img)
    score_data = build_wound_score(profiles, smooth_window=smooth_window)

    wound_score = score_data["wound_score"]
    left, right, band_score = choose_vertical_band(
        wound_score,
        min_band_width=min_band_width,
        max_band_fraction=0.8
    )

    if refine_edges:
        left, right = refine_edges_with_local_minima(
            score_data["std_profile_smooth"],
            left,
            right,
            search_radius=20
        )

    mask = np.zeros_like(img, dtype=bool)
    mask[:, left:right + 1] = True

    return {
        "mask": mask,
        "left_edge": int(left),
        "right_edge": int(right),
        "band_width_px": int(right - left + 1),
        "band_score": float(band_score),
        **profiles,
        **score_data,
    }


# -----------------------------
# Measurements
# -----------------------------
def measure_mask(mask: np.ndarray) -> dict:
    area = int(mask.sum())

    if area == 0:
        return {
            "wound_area_px": 0,
            "orientation": "vertical",
            "mean_width_px": np.nan,
            "min_width_px": np.nan,
            "max_width_px": np.nan,
            "width_n_samples": 0,
            "bbox_xmin": np.nan,
            "bbox_xmax": np.nan,
            "bbox_ymin": np.nan,
            "bbox_ymax": np.nan,
        }

    ys, xs = np.where(mask)
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())

    widths = []
    for row in mask:
        xs_row = np.where(row)[0]
        if len(xs_row) > 1:
            widths.append(int(xs_row[-1] - xs_row[0] + 1))

    return {
        "wound_area_px": area,
        "orientation": "vertical",
        "mean_width_px": float(np.mean(widths)) if widths else np.nan,
        "min_width_px": float(np.min(widths)) if widths else np.nan,
        "max_width_px": float(np.max(widths)) if widths else np.nan,
        "width_n_samples": int(len(widths)),
        "bbox_xmin": xmin,
        "bbox_xmax": xmax,
        "bbox_ymin": ymin,
        "bbox_ymax": ymax,
    }


def qc_flags(mask: np.ndarray, img_shape: tuple[int, int], band_width_px: int) -> dict:
    h, w = img_shape
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return {
            "flag_empty_mask": True,
            "flag_touches_left_border": False,
            "flag_touches_right_border": False,
            "flag_band_too_small": True,
            "flag_band_too_large": False,
        }

    touches_left = xs.min() == 0
    touches_right = xs.max() == w - 1

    return {
        "flag_empty_mask": False,
        "flag_touches_left_border": bool(touches_left),
        "flag_touches_right_border": bool(touches_right),
        "flag_band_too_small": bool(band_width_px < 10),
        "flag_band_too_large": bool(band_width_px > int(0.8 * w)),
    }


# -----------------------------
# Output saving
# -----------------------------
def save_mask(mask: np.ndarray, out_path: Path) -> None:
    mask_img = (mask.astype(np.uint8) * 255)
    cv2.imwrite(str(out_path), mask_img)


def save_overlay(original: np.ndarray,
                 mask: np.ndarray,
                 left_edge: int,
                 right_edge: int,
                 out_path: Path) -> None:
    overlay = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)

    h = original.shape[0]
    cv2.line(overlay, (left_edge, 0), (left_edge, h - 1), (0, 255, 0), 1)
    cv2.line(overlay, (right_edge, 0), (right_edge, h - 1), (255, 0, 0), 1)

    cv2.imwrite(str(out_path), overlay)


def save_debug_panel(original: np.ndarray,
                     processed: np.ndarray,
                     detection: dict,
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
    mask = detection["mask"]
    left = detection["left_edge"]
    right = detection["right_edge"]
    overlay[mask] = [255, 0, 0]
    axes[0, 2].imshow(overlay)
    axes[0, 2].axvline(left, color="lime", linewidth=1)
    axes[0, 2].axvline(right, color="cyan", linewidth=1)
    axes[0, 2].set_title("Detected Wound")
    axes[0, 2].axis("off")

    x = np.arange(len(detection["mean_profile_smooth"]))
    axes[1, 0].plot(x, detection["mean_profile_smooth"])
    axes[1, 0].axvline(left, color="lime", linewidth=1)
    axes[1, 0].axvline(right, color="cyan", linewidth=1)
    axes[1, 0].set_title("Mean Intensity Profile")

    axes[1, 1].plot(x, detection["std_profile_smooth"], label="Std")
    axes[1, 1].plot(x, detection["grad_profile_smooth"], label="Gradient")
    axes[1, 1].plot(x, detection["row_diff_profile_smooth"], label="RowDiff")
    axes[1, 1].axvline(left, color="lime", linewidth=1)
    axes[1, 1].axvline(right, color="cyan", linewidth=1)
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].set_title("Texture Profiles")

    axes[1, 2].plot(x, detection["wound_score"])
    axes[1, 2].axvline(left, color="lime", linewidth=1)
    axes[1, 2].axvline(right, color="cyan", linewidth=1)
    axes[1, 2].set_title("Wound Score")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Main analysis
# -----------------------------
def analyze_image(image_path: Path,
                  mask_dir: Path,
                  overlay_dir: Path,
                  debug_dir: Path,
                  blur_kernel: int,
                  background_kernel: int,
                  smooth_window: int,
                  min_band_width: int) -> dict:
    original = load_gray(image_path)
    processed = preprocess(
        original,
        blur_kernel=blur_kernel,
        background_kernel=background_kernel
    )

    detection = detect_vertical_wound(
        processed,
        smooth_window=smooth_window,
        min_band_width=min_band_width,
        refine_edges=True
    )

    mask = detection["mask"]

    save_mask(mask, mask_dir / f"{image_path.stem}_mask.png")
    save_overlay(
        original,
        mask,
        detection["left_edge"],
        detection["right_edge"],
        overlay_dir / f"{image_path.stem}_overlay.png"
    )
    save_debug_panel(
        original,
        processed,
        detection,
        debug_dir / f"{image_path.stem}_debug.png",
        title=image_path.name
    )

    meta = parse_filename_metadata(image_path.name)
    metrics = measure_mask(mask)
    flags = qc_flags(mask, original.shape, detection["band_width_px"])

    result = {
        **meta,
        **metrics,
        **flags,
        "image_height_px": int(original.shape[0]),
        "image_width_px": int(original.shape[1]),
        "left_edge_px": int(detection["left_edge"]),
        "right_edge_px": int(detection["right_edge"]),
        "band_width_px": int(detection["band_width_px"]),
        "band_score": float(detection["band_score"]),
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

    for key, g in df.groupby("_group_key"):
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
                   min_band_width: int) -> pd.DataFrame:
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
                min_band_width=min_band_width
            )
            print(
                f"  -> left={row['left_edge_px']}, right={row['right_edge_px']}, "
                f"width={row['band_width_px']}, area={row['wound_area_px']}"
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


# -----------------------------
# CLI
# -----------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        description="Batch analysis of vertical scratch/wound assay images."
    )
    parser.add_argument("--input", required=True, help="Input image folder")
    parser.add_argument("--output", required=True, help="Output results folder")
    parser.add_argument("--blur-kernel", type=int, default=5, help="Small Gaussian blur kernel")
    parser.add_argument("--background-kernel", type=int, default=101, help="Large Gaussian kernel for background correction")
    parser.add_argument("--smooth-window", type=int, default=31, help="Smoothing window for column profiles")
    parser.add_argument("--min-band-width", type=int, default=20, help="Minimum expected wound width in pixels")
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
        min_band_width=args.min_band_width
    )

    with pd.option_context("display.max_columns", None, "display.width", 200):
        print("\nPreview:")
        print(df.head())


if __name__ == "__main__":
    main()
