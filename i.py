from pathlib import Path
import argparse
import re

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage import measure, morphology


# -----------------------------
# I/O helpers
# -----------------------------
def load_gray(image_path: Path) -> np.ndarray:
    """
    Load an image as grayscale.
    Supports many common formats including TIF/TIFF if OpenCV can read them.
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    return img


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_filename_metadata(filename: str) -> dict:
    """
    Best-effort parser for metadata from filename.
    This is intentionally flexible.

    Example:
      '24h B1 B_Plate_D_p00_0_B01f00d4.TIF'
      '0H B1 B_Plate_D_p00_0_B01f01d4.TIF'

    Returns a dict with:
      - filename
      - stem
      - time_raw
      - time_value
      - time_unit
      - field_id
    """
    stem = Path(filename).stem
    meta = {
        "filename": filename,
        "stem": stem,
        "time_raw": None,
        "time_value": None,
        "time_unit": None,
        "field_id": None,
    }

    # Match time tokens like 24h, 0H, 48hr, 6hours
    time_match = re.search(r'(\d+)\s*(h|hr|hrs|hour|hours)\b', stem, flags=re.IGNORECASE)
    if time_match:
        meta["time_raw"] = time_match.group(0)
        meta["time_value"] = int(time_match.group(1))
        meta["time_unit"] = "h"

    # Optional field id like B01f00d4
    field_match = re.search(r'(B\d{2}f\d{2}d\d+)', stem, flags=re.IGNORECASE)
    if field_match:
        meta["field_id"] = field_match.group(1)

    return meta


# -----------------------------
# Preprocessing
# -----------------------------
def preprocess(img: np.ndarray, blur_kernel: int = 5) -> np.ndarray:
    """
    Conservative preprocessing:
    - mild Gaussian blur
    - contrast normalization

    Keeps it simple for debugging.
    """
    if blur_kernel % 2 == 0:
        blur_kernel += 1

    blurred = cv2.GaussianBlur(img, (blur_kernel, blur_kernel), 0)
    norm = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)
    return norm


# -----------------------------
# Segmentation helpers
# -----------------------------
def component_score(region, image_shape):
    """
    Score a connected component using:
    - large area
    - centrality
    - elongation preference
    """
    h, w = image_shape
    cy_img, cx_img = h / 2.0, w / 2.0

    ry, rx = region.centroid
    dist = np.sqrt((rx - cx_img) ** 2 + (ry - cy_img) ** 2)
    centrality = 1.0 / (1.0 + dist)

    minr, minc, maxr, maxc = region.bbox
    bbox_h = maxr - minr
    bbox_w = maxc - minc
    elongation = max(bbox_h, bbox_w) / max(1, min(bbox_h, bbox_w))

    return float(region.area) * centrality * elongation


def choose_best_component(mask: np.ndarray):
    """
    Label mask and choose the highest-scoring connected component.
    Returns:
      best_mask, best_region, n_regions
    """
    labeled = measure.label(mask)
    props = measure.regionprops(labeled)

    if not props:
        return np.zeros_like(mask, dtype=bool), None, 0

    scored = [(component_score(r, mask.shape), r) for r in props]
    scored.sort(key=lambda x: x[0], reverse=True)

    best_region = scored[0][1]
    best_mask = labeled == best_region.label
    return best_mask, best_region, len(props)


def segment_candidate(mask: np.ndarray,
                      min_size: int = 500,
                      hole_area: int = 500,
                      close_radius: int = 5) -> tuple[np.ndarray, object, int]:
    """
    Morphologically clean candidate mask and pick best wound region.
    """
    if mask.dtype != bool:
        mask = mask.astype(bool)

    cleaned = morphology.remove_small_objects(mask, min_size=min_size)
    cleaned = morphology.remove_small_holes(cleaned, area_threshold=hole_area)
    cleaned = morphology.binary_closing(cleaned, morphology.disk(close_radius))

    best_mask, best_region, n_regions = choose_best_component(cleaned)
    return best_mask, best_region, n_regions


def segment_wound(processed: np.ndarray,
                  min_size: int = 500,
                  hole_area: int = 500,
                  close_radius: int = 5):
    """
    Try two interpretations:
    - wound is bright
    - wound is dark

    Pick the highest-scoring connected component.
    """
    thresh_val, thresh = cv2.threshold(
        processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    mask_bright = thresh > 0
    mask_dark = ~mask_bright

    candidates = []

    for mask_name, raw_mask in [("bright", mask_bright), ("dark", mask_dark)]:
        best_mask, best_region, n_regions = segment_candidate(
            raw_mask,
            min_size=min_size,
            hole_area=hole_area,
            close_radius=close_radius
        )

        if best_region is not None:
            score = component_score(best_region, processed.shape)
        else:
            score = -1

        candidates.append({
            "mask_type": mask_name,
            "mask": best_mask,
            "region": best_region,
            "n_regions": n_regions,
            "score": score,
            "threshold_value": float(thresh_val),
            "threshold_image": thresh
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    best = candidates[0]

    if best["region"] is None:
        return {
            "mask": np.zeros_like(processed, dtype=bool),
            "mask_type": None,
            "threshold_value": float(thresh_val),
            "threshold_image": thresh,
            "n_regions": 0
        }

    return {
        "mask": best["mask"],
        "mask_type": best["mask_type"],
        "threshold_value": best["threshold_value"],
        "threshold_image": best["threshold_image"],
        "n_regions": best["n_regions"]
    }


# -----------------------------
# Measurements
# -----------------------------
def row_widths(mask: np.ndarray) -> list[int]:
    widths = []
    for row in mask:
        xs = np.where(row)[0]
        if len(xs) > 1:
            widths.append(int(xs[-1] - xs[0] + 1))
    return widths


def col_widths(mask: np.ndarray) -> list[int]:
    widths = []
    for col_idx in range(mask.shape[1]):
        ys = np.where(mask[:, col_idx])[0]
        if len(ys) > 1:
            widths.append(int(ys[-1] - ys[0] + 1))
    return widths


def determine_orientation(mask: np.ndarray) -> str:
    """
    Estimate wound orientation from bounding box:
    - if bbox wider than tall => likely horizontal wound band
    - if bbox taller than wide => likely vertical wound band
    """
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return "unknown"

    bbox_w = int(xs.max() - xs.min() + 1)
    bbox_h = int(ys.max() - ys.min() + 1)

    if bbox_w >= bbox_h:
        return "horizontal"
    return "vertical"


def measure_wound(mask: np.ndarray) -> dict:
    area = int(mask.sum())

    if area == 0:
        return {
            "wound_area_px": 0,
            "orientation": "unknown",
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

    orientation = determine_orientation(mask)

    if orientation == "horizontal":
        widths = row_widths(mask)
    else:
        widths = col_widths(mask)

    return {
        "wound_area_px": area,
        "orientation": orientation,
        "mean_width_px": float(np.mean(widths)) if widths else np.nan,
        "min_width_px": float(np.min(widths)) if widths else np.nan,
        "max_width_px": float(np.max(widths)) if widths else np.nan,
        "width_n_samples": int(len(widths)),
        "bbox_xmin": xmin,
        "bbox_xmax": xmax,
        "bbox_ymin": ymin,
        "bbox_ymax": ymax,
    }


# -----------------------------
# QC / outputs
# -----------------------------
def save_mask(mask: np.ndarray, out_path: Path) -> None:
    mask_img = (mask.astype(np.uint8) * 255)
    cv2.imwrite(str(out_path), mask_img)


def save_overlay(original: np.ndarray, mask: np.ndarray, out_path: Path) -> None:
    overlay = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
    cv2.imwrite(str(out_path), overlay)


def save_debug_panel(original: np.ndarray,
                     processed: np.ndarray,
                     threshold_image: np.ndarray,
                     mask: np.ndarray,
                     out_path: Path,
                     title: str = "") -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original")

    axes[1].imshow(processed, cmap="gray")
    axes[1].set_title("Processed")

    axes[2].imshow(threshold_image, cmap="gray")
    axes[2].set_title("Otsu Threshold")

    axes[3].imshow(mask, cmap="gray")
    axes[3].set_title("Final Mask")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()#avefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def qc_flags(mask: np.ndarray, image_shape: tuple[int, int]) -> dict:
    """
    Simple QC flags.
    """
    h, w = image_shape
    area = int(mask.sum())

    if area == 0:
        return {
            "flag_empty_mask": True,
            "flag_touches_border": False,
            "flag_small_area": True,
        }

    ys, xs = np.where(mask)
    touches_border = (
        xs.min() == 0 or xs.max() == w - 1 or
        ys.min() == 0 or ys.max() == h - 1
    )

    small_area = area < 500

    return {
        "flag_empty_mask": False,
        "flag_touches_border": bool(touches_border),
        "flag_small_area": bool(small_area),
    }


# -----------------------------
# Main analysis
# -----------------------------
def analyze_image(image_path: Path,
                  mask_dir: Path,
                  overlay_dir: Path,
                  debug_dir: Path,
                  blur_kernel: int = 5,
                  min_size: int = 500,
                  hole_area: int = 500,
                  close_radius: int = 5) -> dict:
    original = load_gray(image_path)
    processed = preprocess(original, blur_kernel=blur_kernel)

    seg = segment_wound(
        processed,
        min_size=min_size,
        hole_area=hole_area,
        close_radius=close_radius
    )

    mask = seg["mask"]
    threshold_image = seg["threshold_image"]

    # Save outputs
    save_mask(mask, mask_dir / f"{image_path.stem}_mask.png")
    save_overlay(original, mask, overlay_dir / f"{image_path.stem}_overlay.png")
    save_debug_panel(
        original,
        processed,
        threshold_image,
        mask,
        debug_dir / f"{image_path.stem}_debug.png",
        title=image_path.name
    )

    metrics = measure_wound(mask)
    flags = qc_flags(mask, original.shape)
    meta = parse_filename_metadata(image_path.name)

    result = {}
    result.update(meta)
    result.update(metrics)
    result.update(flags)
    result["image_height_px"] = int(original.shape[0])
    result["image_width_px"] = int(original.shape[1])
    result["mask_type"] = seg["mask_type"]
    result["threshold_value"] = seg["threshold_value"]
    result["n_regions_found"] = int(seg["n_regions"])

    return result


def analyze_folder(input_dir: Path,
                   output_dir: Path,
                   pattern: str = "*",
                   blur_kernel: int = 5,
                   min_size: int = 500,
                   hole_area: int = 500,
                   close_radius: int = 5) -> pd.DataFrame:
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

    if pattern != "*":
        image_paths = [p for p in image_paths if p.match(pattern)]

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
                min_size=min_size,
                hole_area=hole_area,
                close_radius=close_radius
            )
            print(
                f"  -> area={row['wound_area_px']} | "
                f"orientation={row['orientation']} | "
                f"mask_type={row['mask_type']}"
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

    # Optional baseline normalization if timepoints exist
    if "time_value" in df.columns and "wound_area_px" in df.columns:
        df = add_percent_closure(df)

    #out_csv = output_dir / "scratch_results.csv"
    #df.to_csv(out_csv, index=False)
    print(f"\nSaved results to: {out_csv}")
    print(df.head())

    return df


def add_percent_closure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Best-effort baseline normalization:
    For each field_id (or stem if field_id absent), use earliest timepoint as baseline.

    percent_closure = 100 * (1 - current_area / baseline_area)
    """
    df = df.copy()

    if "wound_area_px" not in df.columns or "time_value" not in df.columns:
        return df

    df["percent_closure"] = np.nan
    df["baseline_area_px"] = np.nan

    # Prefer field_id if available
    if "field_id" in df.columns and df["field_id"].notna().any():
        group_key = df["field_id"].fillna(df["stem"])
    else:
        group_key = df["stem"]

    df["_group_key"] = group_key

    for key, g in df.groupby("_group_key"):
        g_valid = g.dropna(subset=["time_value", "wound_area_px"])
        if g_valid.empty:
            continue

        g_valid = g_valid.sort_values("time_value")
        baseline_area = g_valid.iloc[0]["wound_area_px"]

        if pd.isna(baseline_area) or baseline_area == 0:
            continue

        idx = g_valid.index
        df.loc[idx, "baseline_area_px"] = baseline_area
        df.loc[idx, "percent_closure"] = 100.0 * (
            1.0 - df.loc[idx, "wound_area_px"] / baseline_area
        )

    df = df.drop(columns=["_group_key"])
    return df


# -----------------------------
# CLI
# -----------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        description="Batch analysis pipeline for scratch/wound assay images."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input folder containing images"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output folder for results, masks, overlays, debug panels"
    )
    parser.add_argument(
        "--pattern",
        default="*",
        help="Optional glob-style pattern filter"
    )
    parser.add_argument(
        "--blur-kernel",
        type=int,
        default=5,
        help="Gaussian blur kernel size (odd integer)"
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=500,
        help="Minimum connected component size"
    )
    parser.add_argument(
        "--hole-area",
        type=int,
        default=500,
        help="Maximum hole area to fill"
    )
    parser.add_argument(
        "--close-radius",
        type=int,
        default=5,
        help="Morphological closing radius"
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    df = analyze_folder(
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        pattern=args.pattern,
        blur_kernel=args.blur_kernel,
        min_size=args.min_size,
        hole_area=args.hole_area,
        close_radius=args.close_radius
    )

    with pd.option_context("display.max_columns", None, "display.width", 200):
        print("\nPreview:")
        print(df.head())


if __name__ == "__main__":
    main()
