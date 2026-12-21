"""Non-destructive, native-depth grayscale measurements and display windowing.

Measurements use source pixels (not previews). RGB measurements are explicitly
luminance, not raw channel values. No derived display is written to the source.
"""
from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageOps
import tifffile

MAX_ROI_PIXELS = 4_000_000
MAX_DECODE_PIXELS = 24_000_000


def metadata(path):
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            bits = page.bitspersample
            channels = page.samplesperpixel
            if (page.dtype.kind != "u" or page.dtype.itemsize not in (1, 2)
                    or bits not in (8, 16) or channels not in (1, 3, 4)
                    or (channels != 1 and page.shape[-1] != channels)):
                raise ValueError("Expected 8/16-bit grayscale or contiguous RGB(A) TIFF")
            if page.photometric.name not in ("MINISBLACK", "MINISWHITE", "RGB"):
                raise ValueError("Unsupported TIFF photometric interpretation")
            if page.photometric.name == "MINISWHITE":
                raise ValueError("White-is-zero TIFF requires an explicit photometric conversion")
            return dict(width=page.imagewidth, height=page.imagelength, bits=bits,
                        channels=channels, dtype=f"uint{bits}",
                        measurement="native grayscale" if channels == 1 else "rounded RGB luminance",
                        memory_mappable=bool(page.is_memmappable))
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L") or (im.mode == "I" and im.format == "PNG"):
            bits, channels = 16, 1
        elif im.mode in ("1", "L"):
            bits, channels = 8, 1
        elif im.mode in ("RGB", "RGBA", "P"):
            bits, channels = 8, 3 if im.mode != "RGBA" else 4
        else:
            raise ValueError(f"Unsupported source mode {im.mode}")
        return dict(width=im.width, height=im.height, bits=bits, channels=channels,
                    dtype=f"uint{bits}", measurement="native grayscale" if channels == 1 else "rounded RGB luminance",
                    memory_mappable=False)


def _gray(array):
    if array.ndim == 2:
        return np.ascontiguousarray(array, dtype=np.dtype(f"uint{array.dtype.itemsize*8}"))
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("Unsupported pixel layout")
    # Integer arithmetic avoids unintended 8-bit conversion; ignore alpha.
    rgb = array[:, :, :3].astype(np.uint32)
    return ((rgb @ np.array([299, 587, 114], dtype=np.uint32) + 500)//1000).astype(array.dtype)


def _bounds(info, roi, max_pixels=MAX_ROI_PIXELS):
    if len(roi) != 4 or any(type(v) is not int for v in roi):
        raise ValueError("ROI must contain integer x, y, width, height")
    x, y, w, h = roi
    if (min(x, y) < 0 or min(w, h) <= 0 or w*h > max_pixels
            or x+w > info["width"] or y+h > info["height"]):
        raise ValueError(f"ROI must be inside source and contain at most {max_pixels} pixels")
    return x, y, w, h


def read_native_roi(path, roi, max_pixels=MAX_ROI_PIXELS):
    """Return an independent uint8/uint16 grayscale crop and source metadata."""
    info = metadata(path)
    x, y, w, h = _bounds(info, roi, max_pixels)
    dtype = np.dtype(info["dtype"])
    is_tiff = Path(path).suffix.lower() in (".tif", ".tiff")
    if is_tiff and info["memory_mappable"]:
        mapped = tifffile.memmap(path, page=0, mode="r")
        try:
            a = _gray(mapped[y:y+h, x:x+w]).astype(dtype, copy=True)
        finally:
            mapped._mmap.close()
    else:
        if info["width"]*info["height"] > MAX_DECODE_PIXELS:
            raise ValueError("Large native measurements require a memory-mappable TIFF")
        if is_tiff:
            try:
                with tifffile.TiffFile(path) as tif:
                    a = _gray(tif.pages[0].asarray()[y:y+h, x:x+w]).astype(dtype, copy=True)
                return a, info
            except (ValueError, NotImplementedError) as exc:
                if info["channels"] != 1:
                    raise ValueError("Cannot decode TIFF without losing native channel depth") from exc
        with Image.open(path) as im:
            crop = im.crop((x, y, x+w, y+h))
            if info["bits"] == 16:
                if crop.mode not in ("I", "I;16", "I;16B", "I;16L"):
                    raise ValueError("Decoder did not preserve 16-bit grayscale")
                a = np.asarray(crop)
                if a.min() < 0 or a.max() > 65535:
                    raise ValueError("Pixel values outside uint16 range")
                a = a.astype(dtype, copy=True)
            else:
                a = np.asarray(ImageOps.grayscale(crop), dtype=dtype).copy()
    return a, info


def statistics(a):
    p = np.percentile(a, [1, 5, 50, 95, 99])
    return dict(count=int(a.size), minimum=int(a.min()), maximum=int(a.max()),
                mean=float(a.mean()), std=float(a.std()),
                percentiles=dict(zip(("1", "5", "50", "95", "99"), map(float, p))))


def histogram(a, bins=256):
    levels = int(np.iinfo(a.dtype).max)+1
    if type(bins) is not int or bins < 1 or bins > levels or levels % bins:
        raise ValueError("bins must divide the native gray range (power of two)")
    counts = np.bincount(a.ravel(), minlength=levels).reshape(bins, levels//bins).sum(axis=1)
    return counts, levels//bins


def profile(a, start, end, samples=0):
    """Nearest source-pixel intensity samples, with coordinates; no interpolation."""
    if len(start) != 2 or len(end) != 2 or not all(type(v) is int for v in (*start, *end)):
        raise ValueError("Profile endpoints must be integer X/Y pixel indices")
    if not all(0 <= p[0] < a.shape[1] and 0 <= p[1] < a.shape[0] for p in (start, end)):
        raise ValueError("Profile endpoint outside ROI")
    n = samples or max(abs(end[0]-start[0]), abs(end[1]-start[1]))+1
    if type(n) is not int or not 1 <= n <= 4096:
        raise ValueError("Profile supports 1..4096 samples")
    xs = np.rint(np.linspace(start[0], end[0], n)).astype(int)
    ys = np.rint(np.linspace(start[1], end[1], n)).astype(int)
    return dict(x=xs.tolist(), y=ys.tolist(), values=a[ys, xs].tolist())


def window(a, black=None, white=None, gamma=1., auto=False, clahe_clip=0., false_color=False):
    """Map native pixels to display; auto uses ROI p1/p99, gamma >1 brightens.

    CLAHE runs on windowed uint16 before final 8-bit display conversion.
    """
    import cv2
    if (not math.isfinite(gamma) or not .05 <= gamma <= 10
            or not math.isfinite(clahe_clip) or not 0 <= clahe_clip <= 40):
        raise ValueError("gamma must be .05..10; CLAHE clip must be 0..40")
    if auto and (black is not None or white is not None):
        raise ValueError("Choose automatic or explicit window, not both")
    if auto:
        black, white = map(float, np.percentile(a, [1, 99]))
        if black == white:
            white = black+1
    else:
        black = 0. if black is None else float(black)
        white = float(np.iinfo(a.dtype).max) if white is None else float(white)
    if not math.isfinite(black) or not math.isfinite(white) or not black < white:
        raise ValueError("Finite black point below white point required")
    normalized = np.clip((a.astype(np.float32)-black)/(white-black), 0, 1)
    mapped = np.power(normalized, 1/gamma)
    if clahe_clip:
        high = np.rint(mapped*65535).astype(np.uint16)
        mapped = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8,8)).apply(high).astype(np.float32)/65535
    display = np.rint(mapped*255).astype(np.uint8)
    if false_color:
        display = cv2.cvtColor(cv2.applyColorMap(display, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    return display, dict(black=black, white=white, gamma=gamma, auto=auto,
                         clahe_clip=clahe_clip, false_color=false_color,
                         clipped_low=int(np.count_nonzero(a < black)),
                         clipped_high=int(np.count_nonzero(a > white)),
                         display_bits=8, source_bits=a.dtype.itemsize*8)
