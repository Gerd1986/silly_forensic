"""Plan a new microscope project, inspect native pixels and choose disjoint scan windows."""

import math
import re

import numpy as np

import intensity
import stack_model as stack
from tile_grid import parse_tile, plan_tile_grid


def rank(name):
    if name.lower() in ("poly", "polysilicon"):
        return 0
    hit = re.fullmatch(r"m(?:etal)?[ _-]*0*([1-9][0-9]*)", name, re.I)
    return int(hit[1]) if hit else None


def layer_name(index):
    return "Poly" if index == 0 else f"M{index}"


def source_revision(files):
    return stack.fingerprint([stack.stamp(p) for p in files])


def describe(session, root, entry, index):
    name = layer_name(index)
    folder, paths = session.source_files(entry)
    if folder.parent != root or folder != entry:
        raise ValueError(f"{name} must be a direct folder inside the source directory")
    if not paths:
        raise ValueError(f"{entry.name} contains no supported images")
    rev = source_revision(paths)
    if len(paths) == 1:
        info = intensity.metadata(paths[0])
        size = [info["width"], info["height"]]
        if min(size) < 64:
            raise ValueError(f"{name} needs at least 64 pixels on each side for registration")
        if not info["memory_mappable"] and math.prod(size) > intensity.MAX_DECODE_PIXELS:
            raise ValueError(f"{name} requires a memory-mappable TIFF for this image size")
        mode, bits = "single", info["bits"]
    elif any(parse_tile(p) for p in paths):
        if not all(parse_tile(p) for p in paths):
            raise ValueError(
                f"{name} mixes grid tiles with other images. Use Tile_ROW-COL names throughout."
            )
        coords = {parse_tile(p) for p in paths}
        rows, cols = zip(*coords)
        if len(coords) != len(paths):
            raise ValueError(f"Duplicate tile coordinate in {name}")
        holes = (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1) - len(coords)
        if holes:
            raise ValueError(f"{name} has {holes} missing grid positions. Complete the grid first.")
        grid = plan_tile_grid(paths)
        mode, bits, size = "grid", 16 if grid["mode"] == "I;16" else 8, grid["size"]
    else:
        if len(paths) > 48:
            raise ValueError(f"{name} has too many unordered images. Use Tile_ROW-COL names.")
        infos = [intensity.metadata(p) for p in paths]
        if any(m["bits"] != 8 for m in infos):
            raise ValueError(f"Use Tile_ROW-COL names for 16-bit mosaics in {name}")
        pixels = [m["width"] * m["height"] for m in infos]
        if max(pixels) > 24_000_000 or sum(pixels) > 96_000_000:
            raise ValueError(f"{name} exceeds the unordered image budget. Use a tile grid.")
        mode, bits, size = "matching", 8, None
    return dict(
        layer=name,
        folder=str(folder),
        source_count=len(paths),
        source_revision=rev,
        method=mode,
        bits=bits,
        unregistered_size=size,
    )


def plan(
    session,
    folder="",
    folders=None,
    overlap_percent=None,
    pitch=22,
    rois=None,
    max_regions=3,
    auto_activate=True,
):
    """Only read source metadata. Never change the current project or create a directory."""
    if overlap_percent is not None and (
        len(overlap_percent) != 2
        or not all(math.isfinite(v) and 0 < v < 100 for v in overlap_percent)
    ):
        raise ValueError("Provide two overlap percentages between 0 and 100")
    if (
        type(pitch) is not int
        or not 4 <= pitch <= 128
        or type(max_regions) is not int
        or not 1 <= max_regions <= 16
    ):
        raise ValueError("Use pitch 4..128 pixels and 1..16 automatic regions")
    if rois is not None:
        if not 1 <= len(rois) <= 16:
            raise ValueError("Provide 1..16 Poly rectangles or omit rois to choose automatically")
        for i, roi in enumerate(rois):
            if (
                len(roi) != 4
                or any(type(v) is not int for v in roi)
                or min(roi[:2]) < 0
                or min(roi[2:]) < 8
                or max(roi[2:]) > 1536
            ):
                raise ValueError("Each ROI must be [x,y,width,height] with 8..1536 pixels per side")
            if any(
                all(r[k] < roi[k] + roi[k + 2] and roi[k] < r[k] + r[k + 2] for k in (0, 1))
                for r in rois[:i]
            ):
                raise ValueError(
                    "Choose disjoint scan windows to avoid counting the same area twice"
                )
    root = session.resolve_source(folder)
    entries = {
        p.name: p for p in sorted(root.iterdir(), key=lambda p: p.name.casefold()) if p.is_dir()
    }
    if folders is None:
        by_rank = {}
        for name in entries:
            index = rank(name)
            if index is None:
                continue
            if index in by_rank:
                raise ValueError(
                    f"Ambiguous {layer_name(index)} folders. Choose folders explicitly."
                )
            by_rank[index] = name
        if sorted(by_rank) != list(range(len(by_rank))):
            raise ValueError(
                "Select Poly followed by consecutive metals starting at M1. Check for missing layers."
            )
        folders = [by_rank[i] for i in range(len(by_rank))]
    if not 2 <= len(folders) <= 6 or len({name.casefold() for name in folders}) != len(folders):
        raise ValueError("Choose 2..6 distinct subfolders in physical order, Poly, M1, up to M5")
    layers = []
    for i, name in enumerate(folders):
        if name not in entries or rank(name) not in (None, i):
            raise ValueError(f"Expected a direct subfolder for {layer_name(i)}, got {name}")
        item = describe(session, root, entries[name], i)
        if item["method"] == "matching" and overlap_percent is not None:
            raise ValueError("Explicit overlap requires Tile_ROW-COL names")
        layers.append(item)
    if layers[0]["method"] == "single":
        w, h = layers[0]["unregistered_size"]
        for roi in rois or []:
            intensity._bounds(dict(width=w, height=h), roi)
    return dict(
        folder=str(root),
        layers=layers,
        ignored_folders=[k for k in entries if k not in folders],
        pitch=pitch,
        overlap_percent=overlap_percent,
        rois=rois,
        max_regions=max_regions,
        auto_activate=auto_activate,
    )


def axis(n, limit):
    # Stratify the image into disjoint windows. Bound I/O even for wafer-scale images.
    count = min(limit, math.ceil(n / 512))
    side = min(512, n // count)
    return [(round((i + 0.5) * n / count - side / 2), side) for i in range(count)]


def inspect(path, options):
    info = intensity.metadata(path)
    width, height, bits = info["width"], info["height"], info["bits"]
    if min(width, height) < 64:
        raise ValueError("A stitched layer is too small for precision registration")
    samples = []
    # Allocate more samples along the long axis of a narrow scan.
    nx = math.ceil(options["max_regions"] / math.ceil(height / 512))
    ny = math.ceil(options["max_regions"] / math.ceil(width / 512))
    for y, h in axis(height, max(ny, 4)):
        for x, w in axis(width, max(nx, 4)):
            roi = [x, y, w, h]
            sw, sh = min(160, w), min(160, h)
            rect = [x + (w - sw) // 2, y + (h - sh) // 2, sw, sh]
            a, _ = intensity.read_native_roi(path, rect)
            lo, hi = np.percentile(a, [1, 99])
            edge = (
                float(
                    np.mean(np.abs(np.diff(a.astype(np.float32), axis=0)))
                    + np.mean(np.abs(np.diff(a.astype(np.float32), axis=1)))
                )
                / 2
            )
            clipped = float(np.mean((a == 0) | (a == (1 << bits) - 1)))
            samples.append(
                dict(
                    roi=roi,
                    sample=rect,
                    p01=float(lo),
                    p99=float(hi),
                    edge=round(edge, 4),
                    clipped=round(clipped, 5),
                    score=round(edge * math.log1p(hi - lo) * (1 - clipped), 5),
                )
            )
    # Keep an explicit low-signal warning even when this is the only window.
    ordered = sorted(samples, key=lambda s: -s["score"])
    selected = [s["roi"] for s in ordered[: options["max_regions"]] if s["score"] > 0] or [
        ordered[0]["roi"]
    ]
    if options["rois"] is not None:
        selected = options["rois"]
        for roi in selected:
            intensity._bounds(info, roi)
    warnings = []
    if any(s["p99"] - s["p01"] < 2 for s in samples):
        warnings.append("Low native contrast in at least one sample")
    if any(s["clipped"] >= 0.1 for s in samples):
        warnings.append("At least 10% black or white limit pixels in a sample")
    area = sum(w * h for x, y, w, h in selected)
    return dict(
        size=[width, height],
        bits=bits,
        samples=len(samples),
        sample_windows=samples,
        median_range=float(np.median([s["p99"] - s["p01"] for s in samples])),
        median_edge=float(np.median([s["edge"] for s in samples])),
        clipped_pct=round(100 * np.mean([s["clipped"] for s in samples]).item(), 3),
        warnings=warnings,
    ), dict(
        rois=selected,
        pixels=area,
        total_pixels=width * height,
        coverage_pct=round(area * 100 / (width * height), 7),
        automatic=options["rois"] is None,
    )
