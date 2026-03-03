#!/usr/bin/env python3
"""Detect edges in an egg image and fit an ellipse to the egg outline.

Uses a two-stage approach:
1. Threshold-based segmentation with heavy Gaussian blur to isolate
   the egg from the background, ignoring surface text and markings.
2. Canny edge detection on the original image to visualize all edges.
3. Ellipse fitting to the largest contour from the segmentation mask.

Outputs a new image with:
- The detected edges shown as a faint overlay.
- The best-fit ellipse drawn around the egg.
"""

import argparse
import os
import sys

import cv2
import numpy as np


def segment_egg(image):
    """Segment the egg from the background using Otsu thresholding.

    A very heavy Gaussian blur suppresses surface text and detail so
    that the threshold cleanly separates the lighter egg from the
    darker background. Morphological operations fill any remaining
    gaps and smooth the boundary.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (151, 151), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def detect_edges(image, blur_ksize=5, canny_low=30, canny_high=100):
    """Apply Gaussian blur and Canny edge detection on the original image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    return edges


def find_egg_contour(mask):
    """Find the largest contour in the binary mask.

    The largest external contour in a well-framed egg photo corresponds
    to the egg boundary. Requires at least 5 points for ellipse fitting.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    valid = [c for c in contours if len(c) >= 5]
    if not valid:
        return None
    return max(valid, key=cv2.contourArea)


def fit_and_draw_ellipse(image, contour, color=(0, 255, 0), thickness=3):
    """Fit an ellipse to the contour and draw it on a copy of the image.

    Returns (output_image, ellipse_params) where ellipse_params is
    ((cx, cy), (major, minor), angle).
    """
    ellipse = cv2.fitEllipse(contour)
    output = image.copy()
    cv2.ellipse(output, ellipse, color, thickness)
    return output, ellipse


def main():
    parser = argparse.ArgumentParser(
        description="Edge detection and ellipse fitting for egg images."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default="docs/photos/egg_american_sycamore_1a.jpg",
        help="Path to the input image (default: docs/photos/egg_american_sycamore_1a.jpg)",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output image path (default: <input>_ellipse.<ext>)",
    )
    parser.add_argument(
        "--blur", type=int, default=5,
        help="Gaussian blur kernel size for edge detection (default: 5)",
    )
    parser.add_argument(
        "--canny-low", type=int, default=30,
        help="Canny lower threshold (default: 30)",
    )
    parser.add_argument(
        "--canny-high", type=int, default=100,
        help="Canny upper threshold (default: 100)",
    )
    parser.add_argument(
        "--color", default="0,255,0",
        help="Ellipse color as B,G,R (default: 0,255,0 = green)",
    )
    parser.add_argument(
        "--thickness", type=int, default=3,
        help="Ellipse line thickness (default: 3)",
    )
    args = parser.parse_args()

    # Load image
    image = cv2.imread(args.image)
    if image is None:
        print(f"Error: could not read image '{args.image}'", file=sys.stderr)
        sys.exit(1)

    print(f"Image size: {image.shape[1]}x{image.shape[0]}")

    # Stage 1: Segment the egg from the background
    mask = segment_egg(image)

    # Stage 2: Run Canny edge detection on the original for visualization
    edges = detect_edges(image, args.blur, args.canny_low, args.canny_high)

    # Stage 3: Find the egg boundary contour from the segmentation mask
    contour = find_egg_contour(mask)
    if contour is None:
        print("Error: no suitable contour found for ellipse fitting", file=sys.stderr)
        sys.exit(1)

    # Parse color
    color = tuple(int(c) for c in args.color.split(","))

    # Fit ellipse and overlay on original
    output, ellipse = fit_and_draw_ellipse(image, contour, color, args.thickness)

    # Overlay detected edges as a faint highlight
    edge_overlay = output.copy()
    edge_overlay[edges > 0] = (255, 180, 0)  # light blue for edges
    output = cv2.addWeighted(output, 0.7, edge_overlay, 0.3, 0)

    (cx, cy), (major, minor), angle = ellipse
    print(f"Ellipse center: ({cx:.1f}, {cy:.1f})")
    print(f"Axes (major, minor): ({major:.1f}, {minor:.1f})")
    print(f"Rotation angle: {angle:.1f}°")

    # Determine output path
    if args.output:
        out_path = args.output
    else:
        base, ext = os.path.splitext(args.image)
        out_path = f"{base}_ellipse{ext}"

    cv2.imwrite(out_path, output)
    print(f"Saved result to {out_path}")


if __name__ == "__main__":
    main()
