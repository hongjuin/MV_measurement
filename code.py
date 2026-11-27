# version 2
# -*- coding: utf-8 -*-
"""
GROUP PROJECT - AUTOMATED OBJECT DIMENSION MEASUREMENT USING CAPTURED IMAGE

Merged implementation for Members 1-4.

Member 1 : Webcam / image input / saving
Member 2 : Grayscale / Gaussian blur / Canny / threshold / morphology
Member 3 : Connected components / regionprops / contour geometry / boxes
Member 4 : Reference calibration / cm conversion / error analysis / graphs

RUN_MODE = "live"   : final real-time demonstration
RUN_MODE = "batch"  : process saved images for report/evaluation

The project brief requires a fixed top-down camera, reference-based
pixel-per-metric calibration, connected-component analysis, measurement,
at least 10 objects for validation, true-vs-measured tables, absolute error,
percentage relative error, and a working live/static demonstration.
"""

from pathlib import Path
from datetime import datetime
import re

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.measure import label, regionprops, find_contours
from skimage.segmentation import clear_border


# =====================================================================
# 1. CONFIGURATION
# =====================================================================

RUN_MODE = "live"                 # "live" or "batch"

# ------------------------- Member 1 -------------------------
CAMERA_INDEX = 0
CAMERA_WIDTH = 960
CAMERA_HEIGHT = 720

# ------------------------- Member 2 -------------------------
BLUR_KERNEL = (5, 5)
CANNY_LOW = 50
CANNY_HIGH = 150

# Fixed threshold is used by default because the assignment asks the group
# to choose a suitable threshold based on its own analysis.
# Set THRESHOLD_MODE = "otsu" to compare with automatic Otsu thresholding.
THRESHOLD_MODE = "fixed"          # "fixed" or "otsu"
FIXED_THRESHOLD = 150

MORPH_CLOSE_KERNEL_SIZE = 5
MORPH_OPEN_KERNEL_SIZE = 3

# ------------------------- Member 3 -------------------------
MIN_AREA_PX = 800
MAX_AREA_FRACTION = 0.40
REMOVE_BORDER_OBJECTS = True
CONNECTIVITY = 2

CIRCLE_AXIS_RATIO = 0.90
CIRCLE_CIRCULARITY = 0.82
MIN_SOLIDITY = 0.65

# ------------------------- Member 4 -------------------------
# Replace these with the REAL dimensions of the selected reference object.
REFERENCE_LONG_CM = 8.50
REFERENCE_SHORT_CM = 5.40

# "largest"      : largest rectangular object is the reference
# "top_left"     : highest object, then left-most object, is the reference
# "label"        : use REFERENCE_LABEL after sorting detections
REFERENCE_SELECTION = "largest"
REFERENCE_LABEL = "A"

# Reject calibration when the two scale estimates disagree too much.
MAX_REFERENCE_SCALE_DIFFERENCE_PCT = 10.0

# Also check whether the detected reference aspect ratio is close to the
# known physical aspect ratio.
MAX_REFERENCE_ASPECT_ERROR_PCT = 15.0

# ------------------------- Batch -------------------------
BATCH_NUMBER_OF_IMAGES = 5


# =====================================================================
# 2. PROJECT FOLDERS
# =====================================================================

# Resolve the project directory safely in both .py and Jupyter environments.
try:
    PROJECT_ROOT = Path(__file__).resolve().parent
except NameError:
    # In Jupyter, __file__ is usually undefined. The notebook's current
    # working directory must therefore be the project folder.
    PROJECT_ROOT = Path.cwd()

PROJECT_ROOT = PROJECT_ROOT.resolve()
IMAGE_FOLDER = PROJECT_ROOT / "image"
MEMBER2_OUTPUT = PROJECT_ROOT / "member2_output"
MEMBER3_OUTPUT = PROJECT_ROOT / "member3_output"
MEMBER4_OUTPUT = PROJECT_ROOT / "member4_output"
GRAPH_FOLDER = MEMBER4_OUTPUT / "graphs"
CAPTURE_FOLDER = PROJECT_ROOT / "captured_images"

for folder in [
    IMAGE_FOLDER,
    MEMBER2_OUTPUT,
    MEMBER3_OUTPUT,
    MEMBER4_OUTPUT,
    GRAPH_FOLDER,
    CAPTURE_FOLDER,
]:
    folder.mkdir(parents=True, exist_ok=True)

REFERENCE_CONFIG_FILE = MEMBER4_OUTPUT / "reference_config.csv"
GROUND_TRUTH_FILE = MEMBER4_OUTPUT / "ground_truth.csv"
LIGHTING_FILE = MEMBER4_OUTPUT / "lighting_test.csv"
REPEATED_FILE = MEMBER4_OUTPUT / "repeated_test.csv"


def validate_configuration():
    """Fail early with clear messages for invalid user configuration."""
    if RUN_MODE.lower() not in {"live", "batch"}:
        raise ValueError("RUN_MODE must be 'live' or 'batch'.")
    if THRESHOLD_MODE.lower() not in {"fixed", "otsu"}:
        raise ValueError("THRESHOLD_MODE must be 'fixed' or 'otsu'.")
    if REFERENCE_SELECTION.lower() not in {"largest", "top_left", "label"}:
        raise ValueError("REFERENCE_SELECTION must be 'largest', 'top_left', or 'label'.")
    if len(BLUR_KERNEL) != 2 or any(int(v) <= 0 or int(v) % 2 == 0 for v in BLUR_KERNEL):
        raise ValueError("BLUR_KERNEL values must be positive odd integers, e.g. (5, 5).")
    if not (0 <= CANNY_LOW <= CANNY_HIGH <= 255):
        raise ValueError("CANNY thresholds must satisfy 0 <= low <= high <= 255.")
    if not (0 <= FIXED_THRESHOLD <= 255):
        raise ValueError("FIXED_THRESHOLD must be between 0 and 255.")
    if MORPH_CLOSE_KERNEL_SIZE <= 0 or MORPH_OPEN_KERNEL_SIZE <= 0:
        raise ValueError("Morphology kernel sizes must be positive.")
    if MIN_AREA_PX < 0 or not (0 < MAX_AREA_FRACTION <= 1):
        raise ValueError("Area limits are invalid.")
    if CONNECTIVITY not in (1, 2):
        raise ValueError("CONNECTIVITY must be 1 or 2 for 2D images.")
    if REFERENCE_LONG_CM <= 0 or REFERENCE_SHORT_CM <= 0:
        raise ValueError("Reference dimensions must be positive.")
    if CAMERA_WIDTH <= 0 or CAMERA_HEIGHT <= 0:
        raise ValueError("Camera dimensions must be positive.")


def write_image(path, image):
    """Save an image and report failures instead of silently ignoring them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(path), image)
    if not success:
        print(f"WARNING: Could not save image: {path}")
    return success


# =====================================================================
# 3. MEMBER 2 - PREPROCESSING
# =====================================================================

def preprocess_frame(frame):
    """Convert one BGR image into the processing stages used by the project."""
    if frame is None:
        raise ValueError("Input frame is None.")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(
        gray,
        BLUR_KERNEL,
        0,
    )

    edges = cv2.Canny(
        blur,
        CANNY_LOW,
        CANNY_HIGH,
    )

    if THRESHOLD_MODE.lower() == "fixed":
        threshold_value = float(FIXED_THRESHOLD)
        _, binary = cv2.threshold(
            blur,
            FIXED_THRESHOLD,
            255,
            cv2.THRESH_BINARY_INV,
        )
    elif THRESHOLD_MODE.lower() == "otsu":
        threshold_value, binary = cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
        threshold_value = float(threshold_value)
    else:
        raise ValueError("THRESHOLD_MODE must be 'fixed' or 'otsu'.")

    close_kernel = np.ones(
        (MORPH_CLOSE_KERNEL_SIZE, MORPH_CLOSE_KERNEL_SIZE),
        np.uint8,
    )
    closed = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        close_kernel,
    )

    open_kernel = np.ones(
        (MORPH_OPEN_KERNEL_SIZE, MORPH_OPEN_KERNEL_SIZE),
        np.uint8,
    )
    opened = cv2.morphologyEx(
        closed,
        cv2.MORPH_OPEN,
        open_kernel,
    )

    # Border-connected regions are often produced by background shadows.
    # Removing them keeps connected-component analysis focused on objects.
    cleaned_bool = opened > 0
    if REMOVE_BORDER_OBJECTS:
        cleaned_bool = clear_border(cleaned_bool)

    cleaned = cleaned_bool.astype(np.uint8) * 255

    return {
        "original": frame,
        "gray": gray,
        "blur": blur,
        "edges": edges,
        "binary": binary,
        "closed": closed,
        "opened": opened,
        "cleaned": cleaned,
        "threshold_value": threshold_value,
    }


def save_processing_outputs(results, figure_number):
    """Save each processing stage separately for report evidence."""
    outputs = {
        "gray": MEMBER2_OUTPUT / f"Figure_{figure_number}_gray.png",
        "blur": MEMBER2_OUTPUT / f"Figure_{figure_number}_blur.png",
        "edges": MEMBER2_OUTPUT / f"Figure_{figure_number}_canny.png",
        "binary": MEMBER2_OUTPUT / f"Figure_{figure_number}_threshold.png",
        "closed": MEMBER2_OUTPUT / f"Figure_{figure_number}_closed.png",
        "opened": MEMBER2_OUTPUT / f"Figure_{figure_number}_opened.png",
        "cleaned": MEMBER2_OUTPUT / f"Figure_{figure_number}_cleaned.png",
    }

    for key, path in outputs.items():
        write_image(path, results[key])


def save_pair_comparison(left, left_title, right, right_title,
                         output_path, left_is_bgr=False, figure_title=""):
    """Save one side-by-side comparison; useful for the report."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if left_is_bgr:
        left = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        axes[0].imshow(left)
    else:
        axes[0].imshow(left, cmap="gray")

    axes[0].set_title(left_title)
    axes[0].axis("off")

    axes[1].imshow(right, cmap="gray")
    axes[1].set_title(right_title)
    axes[1].axis("off")

    if figure_title:
        fig.suptitle(figure_title, fontsize=14)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_all_pair_comparisons(results, figure_number):
    """Create separate comparison figures rather than one crowded figure."""
    base = MEMBER2_OUTPUT

    save_pair_comparison(
        results["original"],
        "Original",
        results["gray"],
        "Grayscale",
        base / f"Figure_{figure_number}_comparison_1.png",
        left_is_bgr=True,
        figure_title=f"Figure {figure_number} - Original vs Grayscale",
    )

    save_pair_comparison(
        results["gray"],
        "Grayscale",
        results["blur"],
        "Gaussian Blur",
        base / f"Figure_{figure_number}_comparison_2.png",
        figure_title=f"Figure {figure_number} - Grayscale vs Gaussian Blur",
    )

    save_pair_comparison(
        results["blur"],
        "Gaussian Blur",
        results["edges"],
        "Canny Edge Detection",
        base / f"Figure_{figure_number}_comparison_3.png",
        figure_title=f"Figure {figure_number} - Blur vs Canny",
    )

    save_pair_comparison(
        results["blur"],
        "Gaussian Blur",
        results["binary"],
        "Threshold",
        base / f"Figure_{figure_number}_comparison_4.png",
        figure_title=f"Figure {figure_number} - Blur vs Threshold",
    )

    save_pair_comparison(
        results["binary"],
        "Threshold",
        results["closed"],
        "Morphological Closing",
        base / f"Figure_{figure_number}_comparison_5.png",
        figure_title=f"Figure {figure_number} - Threshold vs Closing",
    )

    save_pair_comparison(
        results["closed"],
        "Morphological Closing",
        results["cleaned"],
        "Final Cleaned Mask",
        base / f"Figure_{figure_number}_comparison_6.png",
        figure_title=f"Figure {figure_number} - Closing vs Final Mask",
    )


# =====================================================================
# 4. MEMBER 3 - CONNECTED COMPONENTS / MEASUREMENT
# =====================================================================

def region_contour(region):
    """Return the longest contour in full-image x,y coordinates."""
    padded = np.pad(region.image.astype(float), 1)
    contours = find_contours(padded, 0.5)

    if not contours:
        return None

    contour = max(contours, key=len)

    rows = contour[:, 0] - 1 + region.bbox[0]
    cols = contour[:, 1] - 1 + region.bbox[1]

    return np.column_stack([cols, rows]).astype(np.float32)


def contour_perimeter(points_xy):
    if points_xy is None or len(points_xy) < 2:
        return 0.0

    points = np.vstack([points_xy, points_xy[0]])
    steps = np.diff(points, axis=0)
    return float(np.sum(np.hypot(steps[:, 0], steps[:, 1])))


def min_area_rectangle(contour_xy):
    """Use OpenCV minAreaRect to measure a tilted object."""
    points = contour_xy.reshape(-1, 1, 2).astype(np.float32)
    rect = cv2.minAreaRect(points)
    (cx, cy), (w, h), angle = rect

    box = cv2.boxPoints(rect).astype(np.float32)

    return (
        box,
        max(float(w), float(h)),
        min(float(w), float(h)),
        float(angle),
    )


def classify_shape(major_axis, minor_axis, circularity):
    ratio = minor_axis / major_axis if major_axis > 0 else 0.0

    if ratio >= CIRCLE_AXIS_RATIO and circularity >= CIRCLE_CIRCULARITY:
        return "circle"

    return "rectangle-like"


def measure_region(region, temporary_name="TEMP"):
    area = float(region.area)
    perimeter = float(region.perimeter)
    major = float(region.axis_major_length)
    minor = float(region.axis_minor_length)

    circularity = (
        4.0 * np.pi * area / (perimeter ** 2)
        if perimeter > 0
        else 0.0
    )

    solidity = float(region.solidity) if hasattr(region, "solidity") else 1.0

    if solidity < MIN_SOLIDITY:
        return None

    contour = region_contour(region)
    if contour is None:
        return None

    box, long_side, short_side, angle = min_area_rectangle(contour)

    min_row, min_col, max_row, max_col = region.bbox
    centroid_row, centroid_col = region.centroid

    shape = classify_shape(
        major,
        minor,
        circularity,
    )

    diameter = (
        (major + minor) / 2.0
        if shape == "circle"
        else np.nan
    )

    return {
        "Object": temporary_name,
        "Shape": shape,
        "Centroid_X": float(centroid_col),
        "Centroid_Y": float(centroid_row),
        "Area_px": area,
        "Perimeter_px": perimeter,
        "Contour_Perimeter_px": contour_perimeter(contour),
        "Major_Axis_px": major,
        "Minor_Axis_px": minor,
        "Circularity": float(circularity),
        "Solidity": float(solidity),
        "BBox_Width_px": float(max_col - min_col),
        "BBox_Height_px": float(max_row - min_row),
        "Rot_Length_px": float(long_side),
        "Rot_Width_px": float(short_side),
        "Orientation_deg": float(angle),
        "Diameter_px": diameter,
        "BBox": (
            int(min_row),
            int(min_col),
            int(max_row),
            int(max_col),
        ),
        "Rotated_Box": box,
    }


def detect_objects(mask):
    """Label connected components and measure valid objects."""
    mask_bool = mask > 0

    if REMOVE_BORDER_OBJECTS:
        mask_bool = clear_border(mask_bool)

    label_image = label(
        mask_bool,
        connectivity=CONNECTIVITY,
        background=0,
    )

    image_area = float(mask_bool.size)
    candidates = []

    for region in regionprops(label_image):
        if region.area < MIN_AREA_PX:
            continue

        if region.area > MAX_AREA_FRACTION * image_area:
            continue

        measured = measure_region(region)
        if measured is not None:
            candidates.append(measured)

    # Consistent naming order for batch CSVs and the live display.
    candidates.sort(
        key=lambda item: (
            item["Centroid_Y"],
            item["Centroid_X"],
        )
    )

    for index, obj in enumerate(candidates):
        obj["Object"] = chr(ord("A") + index)

    return candidates, label_image


def draw_measurement_overlay(frame, objects, calibration=None,
                             reference_object=None):
    """Draw final boxes and real-world/pixel dimensions on a frame."""
    output = frame.copy()

    for obj in objects:
        box = obj["Rotated_Box"].astype(np.int32).reshape((-1, 1, 2))

        is_reference = (
            reference_object is not None
            and obj["Object"] == reference_object["Object"]
        )

        color = (255, 0, 255) if is_reference else (0, 255, 0)
        cv2.polylines(
            output,
            [box],
            True,
            color,
            2,
            cv2.LINE_AA,
        )

        cx = int(round(obj["Centroid_X"]))
        cy = int(round(obj["Centroid_Y"]))
        cv2.drawMarker(
            output,
            (cx, cy),
            (255, 255, 0),
            cv2.MARKER_CROSS,
            12,
            2,
        )

        x, y, _, _ = cv2.boundingRect(box)

        if is_reference:
            text = "REFERENCE"
            text_color = (255, 0, 255)
        elif calibration is None or not calibration["valid"]:
            if obj["Shape"] == "circle":
                text = f"{obj['Object']}: D={obj['Diameter_px']:.1f} px"
            else:
                text = (
                    f"{obj['Object']}: "
                    f"W={obj['Rot_Width_px']:.1f}px "
                    f"H={obj['Rot_Length_px']:.1f}px"
                )
            text_color = (0, 255, 255)
        elif obj["Shape"] == "circle":
            diameter_cm = (
                obj["Diameter_px"]
                / calibration["Average_Pixels_per_cm"]
            )
            text = f"{obj['Object']}: D={diameter_cm:.2f} cm"
            text_color = (0, 255, 255)
        else:
            width_cm = (
                obj["Rot_Width_px"]
                / calibration["Pixels_per_cm_Short"]
            )
            height_cm = (
                obj["Rot_Length_px"]
                / calibration["Pixels_per_cm_Long"]
            )
            text = (
                f"{obj['Object']}: "
                f"W={width_cm:.2f} cm "
                f"H={height_cm:.2f} cm"
            )
            text_color = (0, 255, 255)

        cv2.putText(
            output,
            text,
            (x, max(22, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            text_color,
            2,
            cv2.LINE_AA,
        )

    return output


def save_measurements_csv(objects, path, figure_number=None):
    rows = []
    for obj in objects:
        rows.append({
            "Figure": figure_number,
            "Object": obj["Object"],
            "Shape": obj["Shape"],
            "Centroid_X": obj["Centroid_X"],
            "Centroid_Y": obj["Centroid_Y"],
            "Area_px": obj["Area_px"],
            "Perimeter_px": obj["Perimeter_px"],
            "Contour_Perimeter_px": obj["Contour_Perimeter_px"],
            "BBox_Width_px": obj["BBox_Width_px"],
            "BBox_Height_px": obj["BBox_Height_px"],
            "Major_Axis_px": obj["Major_Axis_px"],
            "Minor_Axis_px": obj["Minor_Axis_px"],
            "Circularity": obj["Circularity"],
            "Solidity": obj["Solidity"],
            "Orientation_deg": obj["Orientation_deg"],
            "Rot_Length_px": obj["Rot_Length_px"],
            "Rot_Width_px": obj["Rot_Width_px"],
            "Diameter_px": obj["Diameter_px"],
        })

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


# =====================================================================
# 5. MEMBER 4 - CALIBRATION
# =====================================================================

def build_calibration(reference_object, long_cm=None, short_cm=None):
    """Calculate px/cm and reject obviously inconsistent references."""
    long_cm = REFERENCE_LONG_CM if long_cm is None else float(long_cm)
    short_cm = REFERENCE_SHORT_CM if short_cm is None else float(short_cm)

    if reference_object is None:
        return {
            "valid": False,
            "reason": "No reference object detected.",
        }

    if long_cm <= 0 or short_cm <= 0:
        return {
            "valid": False,
            "reason": "Reference dimensions must be positive.",
        }

    if reference_object["Shape"] == "circle":
        diameter_px = reference_object["Diameter_px"]
        if not np.isfinite(diameter_px):
            return {
                "valid": False,
                "reason": "Invalid circular reference diameter.",
            }

        known_diameter = (long_cm + short_cm) / 2.0
        scale = float(diameter_px) / known_diameter

        return {
            "valid": True,
            "Pixels_per_cm_Long": scale,
            "Pixels_per_cm_Short": scale,
            "Average_Pixels_per_cm": scale,
            "Scale_Difference_pct": 0.0,
            "Aspect_Error_pct": 0.0,
            "reason": "Circular reference accepted.",
        }

    long_px = float(reference_object["Rot_Length_px"])
    short_px = float(reference_object["Rot_Width_px"])

    pixels_long = long_px / long_cm
    pixels_short = short_px / short_cm
    average_scale = (pixels_long + pixels_short) / 2.0

    scale_difference = (
        abs(pixels_long - pixels_short)
        / average_scale
        * 100.0
        if average_scale > 0
        else np.inf
    )

    known_aspect = long_cm / short_cm
    detected_aspect = long_px / short_px if short_px > 0 else np.inf
    aspect_error = abs(detected_aspect - known_aspect) / known_aspect * 100.0

    valid = (
        scale_difference <= MAX_REFERENCE_SCALE_DIFFERENCE_PCT
        and aspect_error <= MAX_REFERENCE_ASPECT_ERROR_PCT
    )

    if valid:
        reason = "Reference calibration accepted."
    else:
        reason = (
            "Reference calibration rejected because the detected reference "
            "does not match the expected physical geometry/scale."
        )

    return {
        "valid": valid,
        "Pixels_per_cm_Long": pixels_long,
        "Pixels_per_cm_Short": pixels_short,
        "Average_Pixels_per_cm": average_scale,
        "Scale_Difference_pct": scale_difference,
        "Aspect_Error_pct": aspect_error,
        "reason": reason,
    }


def select_reference(objects, mode=None, label_name=None):
    """Select a reference object using a documented deterministic rule."""
    if not objects:
        return None

    mode = (REFERENCE_SELECTION if mode is None else mode).lower()
    label_name = REFERENCE_LABEL if label_name is None else str(label_name)

    if mode == "label":
        for obj in objects:
            if obj["Object"] == label_name:
                return obj
        return None

    if mode == "top_left":
        return min(
            objects,
            key=lambda item: (item["Centroid_Y"], item["Centroid_X"]),
        )

    # Default and simplest physical setup: place reference object so that
    # it is the largest rectangular object in the frame.
    rectangles = [
        obj for obj in objects
        if obj["Shape"] != "circle"
    ]
    candidates = rectangles if rectangles else objects

    return max(
        candidates,
        key=lambda item: item["Area_px"],
    )


def convert_to_cm(objects, calibration, reference_object=None,
                  figure_number=None):
    """Convert target objects from pixels to real dimensions."""
    if calibration is None or not calibration["valid"]:
        return pd.DataFrame()

    rows = []

    for obj in objects:
        if reference_object is not None and obj["Object"] == reference_object["Object"]:
            continue

        if obj["Shape"] == "circle":
            diameter_cm = (
                obj["Diameter_px"]
                / calibration["Average_Pixels_per_cm"]
            )
            rows.append({
                "Figure": figure_number,
                "Object": obj["Object"],
                "Shape": obj["Shape"],
                "Measured_Width_cm": diameter_cm,
                "Measured_Height_cm": diameter_cm,
                "Measurement_Type": "Diameter",
            })
        else:
            width_cm = (
                obj["Rot_Width_px"]
                / calibration["Pixels_per_cm_Short"]
            )
            height_cm = (
                obj["Rot_Length_px"]
                / calibration["Pixels_per_cm_Long"]
            )
            rows.append({
                "Figure": figure_number,
                "Object": obj["Object"],
                "Shape": obj["Shape"],
                "Measured_Width_cm": width_cm,
                "Measured_Height_cm": height_cm,
                "Measurement_Type": "Rotated Bounding Box",
            })

    return pd.DataFrame(rows)


# =====================================================================
# 6. MEMBER 4 - CONFIGURATION / EVALUATION
# =====================================================================

def create_reference_template():
    if REFERENCE_CONFIG_FILE.exists():
        return

    rows = []
    for figure in range(1, BATCH_NUMBER_OF_IMAGES + 1):
        rows.append({
            "Figure": figure,
            "Reference_Object": "",
            "Reference_Long_cm": "",
            "Reference_Short_cm": "",
        })

    pd.DataFrame(rows).to_csv(
        REFERENCE_CONFIG_FILE,
        index=False,
    )


def load_reference_config():
    """Load optional per-image reference selection/dimensions."""
    create_reference_template()

    try:
        df = pd.read_csv(REFERENCE_CONFIG_FILE)
    except Exception:
        return None

    required = {
        "Figure",
        "Reference_Object",
        "Reference_Long_cm",
        "Reference_Short_cm",
    }

    if not required.issubset(df.columns):
        print("WARNING: reference_config.csv columns are incomplete.")
        return None

    return df


def get_reference_config_row(reference_config, figure_number):
    if reference_config is None:
        return None

    rows = reference_config[
        pd.to_numeric(reference_config["Figure"], errors="coerce")
        == figure_number
    ]

    if rows.empty:
        return None

    row = rows.iloc[0]
    label_name = str(row["Reference_Object"]).strip()

    if not label_name:
        return None

    try:
        long_cm = float(row["Reference_Long_cm"])
        short_cm = float(row["Reference_Short_cm"])
    except (TypeError, ValueError):
        return None

    if long_cm <= 0 or short_cm <= 0:
        return None

    return {
        "label": label_name,
        "long_cm": long_cm,
        "short_cm": short_cm,
    }


def create_ground_truth_template(calibrated_df):
    if GROUND_TRUTH_FILE.exists():
        return

    rows = []
    for _, row in calibrated_df.iterrows():
        rows.append({
            "Figure": int(row["Figure"]),
            "Object": str(row["Object"]),
            "Shape": str(row["Shape"]),
            "True_Width_cm": "",
            "True_Height_cm": "",
        })

    pd.DataFrame(rows).to_csv(
        GROUND_TRUTH_FILE,
        index=False,
    )


def create_optional_templates():
    if not LIGHTING_FILE.exists():
        pd.DataFrame(columns=[
            "Condition",
            "Figure",
            "Object",
            "True_Width_cm",
            "True_Height_cm",
            "Measured_Width_cm",
            "Measured_Height_cm",
        ]).to_csv(LIGHTING_FILE, index=False)

    if not REPEATED_FILE.exists():
        pd.DataFrame(columns=[
            "Test_No",
            "Object",
            "True_Width_cm",
            "True_Height_cm",
            "Measured_Width_cm",
            "Measured_Height_cm",
        ]).to_csv(REPEATED_FILE, index=False)


def percentage_error(true_value, measured_value):
    true_value = float(true_value)
    if true_value == 0:
        return np.nan
    return abs(float(measured_value) - true_value) / abs(true_value) * 100.0


def evaluate_ground_truth(calibrated_df):
    if calibrated_df.empty or not GROUND_TRUTH_FILE.exists():
        return None

    gt = pd.read_csv(GROUND_TRUTH_FILE)
    if gt.empty:
        return None

    required = {
        "Figure",
        "Object",
        "True_Width_cm",
        "True_Height_cm",
    }
    if not required.issubset(gt.columns):
        raise ValueError("ground_truth.csv has missing required columns.")

    gt["Figure"] = pd.to_numeric(gt["Figure"], errors="coerce")
    gt["Object"] = gt["Object"].astype(str).str.strip()
    gt["True_Width_cm"] = pd.to_numeric(gt["True_Width_cm"], errors="coerce")
    gt["True_Height_cm"] = pd.to_numeric(gt["True_Height_cm"], errors="coerce")

    gt = gt.dropna(
        subset=["Figure", "True_Width_cm", "True_Height_cm"]
    )
    gt = gt[(gt["True_Width_cm"] != 0) & (gt["True_Height_cm"] != 0)]

    merged = calibrated_df.merge(
        gt[
            [
                "Figure",
                "Object",
                "True_Width_cm",
                "True_Height_cm",
            ]
        ],
        on=["Figure", "Object"],
        how="inner",
    )

    if merged.empty:
        return None

    merged["Width_Absolute_Error_cm"] = (
        merged["Measured_Width_cm"] - merged["True_Width_cm"]
    ).abs()

    merged["Height_Absolute_Error_cm"] = (
        merged["Measured_Height_cm"] - merged["True_Height_cm"]
    ).abs()

    merged["Width_Percentage_Error"] = (
        merged["Width_Absolute_Error_cm"]
        / merged["True_Width_cm"].abs()
        * 100.0
    )

    merged["Height_Percentage_Error"] = (
        merged["Height_Absolute_Error_cm"]
        / merged["True_Height_cm"].abs()
        * 100.0
    )

    merged["Within_10pct_Width"] = (
        merged["Width_Percentage_Error"] < 10.0
    )

    merged["Within_10pct_Height"] = (
        merged["Height_Percentage_Error"] < 10.0
    )

    return merged


def save_evaluation_outputs(evaluation_df):
    if evaluation_df is None or evaluation_df.empty:
        return

    evaluation_df.to_csv(
        MEMBER4_OUTPUT / "evaluation_results.csv",
        index=False,
    )

    labels = (
        evaluation_df["Figure"].astype(int).astype(str)
        + "-"
        + evaluation_df["Object"].astype(str)
    )

    summary = pd.DataFrame([{
        "Objects_Evaluated": len(evaluation_df),
        "Mean_Width_Percentage_Error": evaluation_df[
            "Width_Percentage_Error"
        ].mean(),
        "Mean_Height_Percentage_Error": evaluation_df[
            "Height_Percentage_Error"
        ].mean(),
        "Max_Width_Percentage_Error": evaluation_df[
            "Width_Percentage_Error"
        ].max(),
        "Max_Height_Percentage_Error": evaluation_df[
            "Height_Percentage_Error"
        ].max(),
        "Width_Within_10pct": int(
            evaluation_df["Within_10pct_Width"].sum()
        ),
        "Height_Within_10pct": int(
            evaluation_df["Within_10pct_Height"].sum()
        ),
    }])

    summary.to_csv(
        MEMBER4_OUTPUT / "summary.csv",
        index=False,
    )

    plt.figure(figsize=(11, 6))
    plt.bar(
        labels,
        evaluation_df["Width_Percentage_Error"],
    )
    plt.axhline(10.0, linestyle="--", label="10% reference")
    plt.xlabel("Object")
    plt.ylabel("Percentage Relative Error (%)")
    plt.title("Width Measurement Percentage Error")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "width_percentage_error.png", dpi=300)
    plt.close()

    plt.figure(figsize=(11, 6))
    plt.bar(
        labels,
        evaluation_df["Height_Percentage_Error"],
    )
    plt.axhline(10.0, linestyle="--", label="10% reference")
    plt.xlabel("Object")
    plt.ylabel("Percentage Relative Error (%)")
    plt.title("Height Measurement Percentage Error")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "height_percentage_error.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.scatter(
        evaluation_df["True_Width_cm"],
        evaluation_df["Measured_Width_cm"],
    )
    low = min(
        evaluation_df["True_Width_cm"].min(),
        evaluation_df["Measured_Width_cm"].min(),
    )
    high = max(
        evaluation_df["True_Width_cm"].max(),
        evaluation_df["Measured_Width_cm"].max(),
    )
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("True Width (cm)")
    plt.ylabel("Measured Width (cm)")
    plt.title("Actual vs Measured Width")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "actual_vs_measured_width.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.scatter(
        evaluation_df["True_Height_cm"],
        evaluation_df["Measured_Height_cm"],
    )
    low = min(
        evaluation_df["True_Height_cm"].min(),
        evaluation_df["Measured_Height_cm"].min(),
    )
    high = max(
        evaluation_df["True_Height_cm"].max(),
        evaluation_df["Measured_Height_cm"].max(),
    )
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("True Height (cm)")
    plt.ylabel("Measured Height (cm)")
    plt.title("Actual vs Measured Height")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "actual_vs_measured_height.png", dpi=300)
    plt.close()


def evaluate_lighting_test():
    """Optional robustness experiment required for the discussion section."""
    if not LIGHTING_FILE.exists():
        return None

    df = pd.read_csv(LIGHTING_FILE)
    if df.empty:
        return None

    numeric = [
        "True_Width_cm",
        "True_Height_cm",
        "Measured_Width_cm",
        "Measured_Height_cm",
    ]

    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=numeric)
    if df.empty:
        return None

    df["Width_Percentage_Error"] = (
        (df["Measured_Width_cm"] - df["True_Width_cm"]).abs()
        / df["True_Width_cm"].abs()
        * 100.0
    )
    df["Height_Percentage_Error"] = (
        (df["Measured_Height_cm"] - df["True_Height_cm"]).abs()
        / df["True_Height_cm"].abs()
        * 100.0
    )

    df.to_csv(
        MEMBER4_OUTPUT / "lighting_evaluation.csv",
        index=False,
    )

    summary = (
        df.groupby("Condition", as_index=False)[
            ["Width_Percentage_Error", "Height_Percentage_Error"]
        ]
        .mean()
    )

    summary.to_csv(
        MEMBER4_OUTPUT / "lighting_summary.csv",
        index=False,
    )

    x = np.arange(len(summary))
    width = 0.35

    plt.figure(figsize=(9, 6))
    plt.bar(
        x - width / 2,
        summary["Width_Percentage_Error"],
        width,
        label="Width Error",
    )
    plt.bar(
        x + width / 2,
        summary["Height_Percentage_Error"],
        width,
        label="Height Error",
    )
    plt.xticks(x, summary["Condition"])
    plt.xlabel("Lighting Condition")
    plt.ylabel("Average Percentage Error (%)")
    plt.title("Lighting Sensitivity Test")
    plt.legend()
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "lighting_error.png", dpi=300)
    plt.close()

    return df


def evaluate_repeated_test():
    """Optional repeatability experiment."""
    if not REPEATED_FILE.exists():
        return None

    df = pd.read_csv(REPEATED_FILE)
    if df.empty:
        return None

    numeric = [
        "Test_No",
        "True_Width_cm",
        "True_Height_cm",
        "Measured_Width_cm",
        "Measured_Height_cm",
    ]

    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=numeric)
    if df.empty:
        return None

    df["Width_Percentage_Error"] = (
        (df["Measured_Width_cm"] - df["True_Width_cm"]).abs()
        / df["True_Width_cm"].abs()
        * 100.0
    )
    df["Height_Percentage_Error"] = (
        (df["Measured_Height_cm"] - df["True_Height_cm"]).abs()
        / df["True_Height_cm"].abs()
        * 100.0
    )

    df.to_csv(
        MEMBER4_OUTPUT / "repeated_evaluation.csv",
        index=False,
    )

    summary = []
    for object_name, group in df.groupby("Object"):
        summary.append({
            "Object": object_name,
            "Number_of_tests": len(group),
            "Mean_Width_cm": group["Measured_Width_cm"].mean(),
            "Std_Width_cm": group["Measured_Width_cm"].std(ddof=1),
            "Min_Width_cm": group["Measured_Width_cm"].min(),
            "Max_Width_cm": group["Measured_Width_cm"].max(),
            "Mean_Height_cm": group["Measured_Height_cm"].mean(),
            "Std_Height_cm": group["Measured_Height_cm"].std(ddof=1),
            "Min_Height_cm": group["Measured_Height_cm"].min(),
            "Max_Height_cm": group["Measured_Height_cm"].max(),
            "Mean_Width_Percentage_Error": group["Width_Percentage_Error"].mean(),
            "Mean_Height_Percentage_Error": group["Height_Percentage_Error"].mean(),
        })

    pd.DataFrame(summary).to_csv(
        MEMBER4_OUTPUT / "repeated_summary.csv",
        index=False,
    )

    plt.figure(figsize=(10, 6))
    for object_name, group in df.groupby("Object"):
        plt.plot(
            group["Test_No"],
            group["Measured_Width_cm"],
            marker="o",
            label=f"{object_name} width",
        )
    plt.xlabel("Test Number")
    plt.ylabel("Measured Width (cm)")
    plt.title("Repeated Measurement Test")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "repeated_measurements.png", dpi=300)
    plt.close()

    return df


# =====================================================================
# 7. BATCH MODE - REPORT / DATA GENERATION
# =====================================================================

def run_batch_mode():
    print("=" * 75)
    print("BATCH MODE - IMAGE PROCESSING / MEASUREMENT / EVALUATION")
    print("=" * 75)

    if not IMAGE_FOLDER.exists():
        print(f"ERROR: Image folder does not exist: {IMAGE_FOLDER}")
        return

    image_files = [IMAGE_FOLDER / f"Figure_{i}.png" for i in range(1, BATCH_NUMBER_OF_IMAGES + 1)]
    available_images = [p for p in image_files if p.is_file()]
    if not available_images:
        print(f"ERROR: No expected batch images found in: {IMAGE_FOLDER}")
        print(f"Expected filenames: Figure_1.png through Figure_{BATCH_NUMBER_OF_IMAGES}.png")
        return

    reference_config = load_reference_config()
    create_optional_templates()

    all_calibrated = []

    for figure_number in range(1, BATCH_NUMBER_OF_IMAGES + 1):
        image_path = IMAGE_FOLDER / f"Figure_{figure_number}.png"

        if not image_path.exists():
            print(f"WARNING: missing {image_path}")
            continue

        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"WARNING: cannot read {image_path}")
            continue

        results = preprocess_frame(frame)
        save_processing_outputs(results, figure_number)
        save_all_pair_comparisons(results, figure_number)

        objects, _ = detect_objects(results["cleaned"])

        print(
            f"\nFigure {figure_number}: "
            f"{len(objects)} detected object(s); "
            f"threshold={results['threshold_value']:.1f}"
        )

        save_measurements_csv(
            objects,
            MEMBER3_OUTPUT / f"Figure_{figure_number}_measurements.csv",
            figure_number=figure_number,
        )

        cfg = get_reference_config_row(
            reference_config,
            figure_number,
        )

        if cfg is not None:
            reference = select_reference(
                objects,
                mode="label",
                label_name=cfg["label"],
            )
            long_cm = cfg["long_cm"]
            short_cm = cfg["short_cm"]
        else:
            reference = select_reference(objects)
            long_cm = REFERENCE_LONG_CM
            short_cm = REFERENCE_SHORT_CM

        calibration = build_calibration(
            reference,
            long_cm=long_cm,
            short_cm=short_cm,
        )

        print(
            "  Reference:",
            reference["Object"] if reference is not None else "NONE",
        )
        print(
            "  Calibration:",
            "VALID" if calibration["valid"] else "INVALID",
        )
        print(
            "  Reason:",
            calibration["reason"],
        )

        if "Scale_Difference_pct" in calibration:
            print(
                f"  Scale difference: "
                f"{calibration['Scale_Difference_pct']:.2f}%"
            )
            print(
                f"  Aspect-ratio error: "
                f"{calibration['Aspect_Error_pct']:.2f}%"
            )

        annotated = draw_measurement_overlay(
            frame,
            objects,
            calibration=calibration,
            reference_object=reference,
        )

        write_image(
            MEMBER3_OUTPUT / f"Figure_{figure_number}_measured.png",
            annotated,
        )

        pd.DataFrame([{
            "Figure": figure_number,
            "Reference_Object": (
                reference["Object"] if reference is not None else ""
            ),
            "Pixels_per_cm_Long": calibration.get("Pixels_per_cm_Long", np.nan),
            "Pixels_per_cm_Short": calibration.get("Pixels_per_cm_Short", np.nan),
            "Average_Pixels_per_cm": calibration.get("Average_Pixels_per_cm", np.nan),
            "Scale_Difference_pct": calibration.get("Scale_Difference_pct", np.nan),
            "Aspect_Error_pct": calibration.get("Aspect_Error_pct", np.nan),
            "Calibration_Valid": calibration.get("valid", False),
        }]).to_csv(
            MEMBER4_OUTPUT / f"Figure_{figure_number}_calibration.csv",
            index=False,
        )

        if calibration["valid"]:
            calibrated = convert_to_cm(
                objects,
                calibration,
                reference_object=reference,
                figure_number=figure_number,
            )
            if not calibrated.empty:
                all_calibrated.append(calibrated)

    if all_calibrated:
        calibrated_df = pd.concat(
            all_calibrated,
            ignore_index=True,
        )
        calibrated_df.to_csv(
            MEMBER4_OUTPUT / "calibrated_measurements.csv",
            index=False,
        )

        create_ground_truth_template(calibrated_df)

        evaluation_df = evaluate_ground_truth(calibrated_df)
        if evaluation_df is not None:
            save_evaluation_outputs(evaluation_df)
            print("\nGround-truth evaluation completed.")
        else:
            print(
                "\nGround truth is not filled yet. Edit:\n",
                GROUND_TRUTH_FILE,
            )
    else:
        create_ground_truth_template(pd.DataFrame(columns=[
            "Figure",
            "Object",
            "Shape",
        ]))
        print(
            "\nNo valid calibrated measurements were produced. "
            "Use a clearly detected reference object in the same plane "
            "as the target objects."
        )

    lighting = evaluate_lighting_test()
    if lighting is not None:
        print("Lighting evaluation generated.")

    repeated = evaluate_repeated_test()
    if repeated is not None:
        print("Repeated-measurement evaluation generated.")

    print("\nBatch mode completed.")
    print("Member 2 output:", MEMBER2_OUTPUT)
    print("Member 3 output:", MEMBER3_OUTPUT)
    print("Member 4 output:", MEMBER4_OUTPUT)


# =====================================================================
# 8. LIVE MODE - FINAL DEMONSTRATION
# =====================================================================

def run_live_mode():
    """Continuously process and display the latest webcam frame in real time."""
    cap = cv2.VideoCapture(CAMERA_INDEX)


    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Cannot open webcam index {CAMERA_INDEX}. "
            "Check CAMERA_INDEX (commonly 0 or 1), and close other apps using the webcam."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Requested camera resolution: {CAMERA_WIDTH}x{CAMERA_HEIGHT}")
    print(f"Camera reported resolution: {actual_width}x{actual_height}")
    print("=" * 75)
    print("REAL-TIME OBJECT DIMENSION MEASUREMENT")
    print("=" * 75)
    print("Every webcam frame is processed continuously.")
    print("S = save current annotated frame")
    print("P = save current preprocessing stages")
    print("Q = quit")
    print("Reference selection:", REFERENCE_SELECTION)
    print("Threshold mode:", THRESHOLD_MODE)

    window_name = "Automated Object Dimension Measurement - LIVE"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    latest_annotated = None
    latest_results = None

    def save_annotated():
        if latest_annotated is None:
            print("No live frame available to save yet.")
            return
        filename = CAPTURE_FOLDER / datetime.now().strftime(
            "capture_%Y%m%d_%H%M%S_%f.png"
        )
        ok = write_image(filename, latest_annotated)
        print("Saved:" if ok else "Could not save:", filename)

    def save_processing_snapshot():
        if latest_results is None:
            print("No preprocessing result available to save yet.")
            return

        folder = CAPTURE_FOLDER / datetime.now().strftime(
            "snapshot_%Y%m%d_%H%M%S_%f"
        )
        folder.mkdir(parents=True, exist_ok=True)

        for key in [
            "gray",
            "blur",
            "edges",
            "binary",
            "closed",
            "opened",
            "cleaned",
        ]:
            write_image(folder / f"{key}.png", latest_results[key])

        print("Saved processing snapshot:", folder)

    frame_count = 0
    fps = 0.0
    fps_start_time = datetime.now()

    try:
        while True:
            # ---------------------------------------------------------
            # 1. Get the newest camera frame (do not process only once).
            # ---------------------------------------------------------
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Warning: webcam frame could not be read. Retrying...")
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                continue


            # ---------------------------------------------------------
            # 2. Process this frame from the beginning of the pipeline.
            # ---------------------------------------------------------
            results = preprocess_frame(frame)
            objects, _ = detect_objects(results["cleaned"])


            # ---------------------------------------------------------
            # 3. Re-select the reference and recalculate calibration
            #    using the current frame, so the result stays live.
            # ---------------------------------------------------------
            reference = select_reference(objects)
            calibration = build_calibration(reference)


            # ---------------------------------------------------------
            # 4. Create the live measurement/status overlays.
            # ---------------------------------------------------------
            if calibration["valid"]:
                status = (
                    f"Calibration OK | "
                    f"Scale={calibration['Average_Pixels_per_cm']:.2f} px/cm | "
                    f"RefDiff={calibration['Scale_Difference_pct']:.2f}%"
                )
            else:
                status = "Calibration NOT READY | " + calibration["reason"]


            annotated = draw_measurement_overlay(
                frame,
                objects,
                calibration=calibration,
                reference_object=reference,
            )

            cv2.putText(
                annotated,
                f"Objects detected: {len(objects)}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                annotated,
                status,
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Keep the most recent frame and preprocessing results for
            # the S and P keyboard shortcuts. These are updated every loop.
            latest_annotated = annotated.copy()
            latest_results = results


            # ---------------------------------------------------------
            # 5. Display the newest annotated frame immediately.
            #    OpenCV's window refresh is used instead of Matplotlib's
            #    plotting loop to reduce live-display overhead.
            # ---------------------------------------------------------
            frame_count += 1
            elapsed = (datetime.now() - fps_start_time).total_seconds()
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start_time = datetime.now()


            cv2.putText(
                annotated,
                f"Live processing FPS: {fps:.1f}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, annotated)


            # ---------------------------------------------------------
            # 6. Handle keyboard commands without stopping the live loop.
            # ---------------------------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s") or key == ord("S"):
                save_annotated()
            elif key == ord("p") or key == ord("P"):
                save_processing_snapshot()
            elif key == ord("q") or key == ord("Q"):
                print("Quitting live measurement...")
                break


    finally:
        # Always release the camera and close the display, even if an error
        # occurs while processing a frame.
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released. Live system stopped.")


# =====================================================================
# 9. MAIN
# =====================================================================

def main():
    validate_configuration()
    print("Project root:", PROJECT_ROOT)

    if RUN_MODE.lower() == "live":
        run_live_mode()
    elif RUN_MODE.lower() == "batch":
        run_batch_mode()
    else:
        raise ValueError("RUN_MODE must be 'live' or 'batch'.")


if __name__ == "__main__":
    main()
