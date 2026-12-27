"""Bounded detector input, in original grayscale units even for BigTIFF."""

import cv2
import numpy as np

try:
    from .intensity import read_native_roi
except ImportError:
    from intensity import read_native_roi

MAX_ROI_PIXELS = 12_000_000


def read_gray_roi(image_path, roi, max_pixels=MAX_ROI_PIXELS):
    return read_native_roi(image_path, roi, max_pixels=max_pixels)[0]


def binary_mask(gray, threshold=0, invert=False):
    """Quantize only the final two-valued mask. A zero threshold requests Otsu."""
    maximum = np.iinfo(gray.dtype).max
    if type(threshold) is not int or not 0 <= threshold <= maximum:
        raise ValueError(f"Native threshold must be 0..{maximum}")
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if threshold == 0:
        mode |= cv2.THRESH_OTSU
    used, output = cv2.threshold(gray, threshold, 255, mode)
    return used, output.astype(np.uint8, copy=False)
