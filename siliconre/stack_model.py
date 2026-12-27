"""Source-pixel landmarks, stack paths and calibrated multi-layer crops."""

import hashlib
import json
import math
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import numpy as np
from analysis_store import fit_references
from image_preview import image_size
from image_regions import layer_path, render_region
from layer_alignment import load_alignment
from sem_metadata import read_fei_position


def exists(db, table):
    return bool(
        db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    )


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def lock(db):
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")


def records(db, table):
    if not exists(db, table):
        return []
    return [
        dict(json.loads(body), id=key, revision=rev)
        for key, rev, body in db.execute(f"SELECT id,rev,body FROM {table} ORDER BY id")
    ]


def get(db, table, key):
    row = (
        db.execute(f"SELECT rev,body FROM {table} WHERE id=?", (key,)).fetchone()
        if exists(db, table)
        else None
    )
    if row is None:
        raise ValueError(f"Unknown {table} ID: {key}")
    return dict(json.loads(row[1]), id=key, revision=row[0])


def put(db, table, body, key=None, expected=None):
    lock(db)
    db.execute(
        f"CREATE TABLE IF NOT EXISTS {table}(id TEXT PRIMARY KEY, rev INTEGER NOT NULL, body TEXT NOT NULL)"
    )
    key = key or uuid4().hex
    if expected is None:
        if db.execute(f"SELECT 1 FROM {table} WHERE id=?", (key,)).fetchone():
            raise ValueError("ID exists; supply its expected revision")
        rev = 1
        db.execute(f"INSERT INTO {table} VALUES(?,?,?)", (key, rev, encode(body)))
    else:
        rev = expected + 1
        if (
            db.execute(
                f"UPDATE {table} SET rev=?,body=? WHERE id=? AND rev=?",
                (rev, encode(body), key, expected),
            ).rowcount
            != 1
        ):
            raise ValueError("Revision changed; reload before saving")
    return dict(body, id=key, revision=rev)


def stamp(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


@lru_cache(maxsize=32)
def manifest(path, size, modified):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def tiles(path):
    side = path.with_suffix(".sources.json")
    return manifest(*stamp(side)) if side.is_file() else {}


def endpoint(path, xy):
    if len(xy) != 2 or not all(
        math.isfinite(v) and 0 <= v < n for v, n in zip(xy, image_size(path))
    ):
        raise ValueError("Anchor outside original layer")
    result = {"xy": list(xy)}
    data = tiles(path)
    size = data.get("tile_size")
    if size:
        for tile in reversed(data.get("sources", [])):
            if not isinstance(tile, dict) or "position" not in tile:
                continue
            offset = [v - origin for v, origin in zip(xy, tile["position"])]
            if all(0 <= v < n for v, n in zip(offset, size)):
                result.update(tile=tile["path"], tile_xy=offset)
                if "row" in tile and "column" in tile:
                    result["tile_grid"] = [tile["row"], tile["column"]]
                break
    return result


def locate(path, point):
    if "tile" in point:
        for tile in tiles(path).get("sources", []):
            if not isinstance(tile, dict) or "position" not in tile:
                continue
            same_grid = (
                "tile_grid" in point
                and [tile.get("row"), tile.get("column")] == point["tile_grid"]
                and Path(tile["path"]).name == Path(point["tile"]).name
            )
            if tile.get("path") == point["tile"] or same_grid:
                return [a + b for a, b in zip(tile["position"], point["tile_xy"])]
        raise ValueError(f"Anchor source tile missing: {point['tile']}")
    return point["xy"]


def save_anchor(
    db, project, source, source_xy, target, target_xy, role="fit", label="", key=None, expected=None
):
    if source == target or role not in ("fit", "check", "disabled"):
        raise ValueError("Select distinct layers and a fit, check or disabled role")
    ends = {
        name: endpoint(layer_path(db, project, name), point)
        for name, point in [(source, source_xy), (target, target_xy)]
    }
    return put(db, "stack_anchors", dict(ends=ends, role=role, label=label), key, expected)


@lru_cache(maxsize=32)
def fei_scale(path, size, modified):
    info = read_fei_position(path)
    return [n * 1e6 for n in info["pixel_size_m"]] if info else None


def pixel_scale(path):
    tile_list = tiles(path).get("sources", [])
    sample = tile_list[0] if tile_list else None
    original = Path(sample["path"]) if isinstance(sample, dict) and "path" in sample else path
    if original.is_file() and (original != path or path.stat().st_size < 24_000_000):
        return fei_scale(*stamp(original))
    return None


def settings(db):
    return next(
        iter(records(db, "stack_settings")),
        {
            "id": "stack",
            "revision": 0,
            "reference": "",
            "pixel_size_um": None,
            "model": "similarity",
        },
    )


def configure(db, project, reference, pixel_size_um, model, expected_revision):
    layer_path(db, project, reference)
    if model not in ("similarity", "affine"):
        raise ValueError("Expected similarity or affine")
    if pixel_size_um is not None and (
        len(pixel_size_um) != 2 or not all(math.isfinite(v) and v > 0 for v in pixel_size_um)
    ):
        raise ValueError("Pixel calibration requires positive X and Y in micrometres")
    return put(
        db,
        "stack_settings",
        dict(reference=reference, pixel_size_um=pixel_size_um, model=model),
        "stack",
        expected_revision or None,
    )


def resolve(db, project, base, layers, use_precision=True):
    if not layers or len(layers) > 16 or len(set(layers)) != len(layers):
        raise ValueError("Choose 1 to 16 distinct layers")
    paths = {
        name: layer_path(db, project, name) for (name,) in db.execute("SELECT name FROM layers")
    }
    if base not in paths or any(layer not in paths for layer in layers):
        raise ValueError("Unknown stack layer")
    groups = defaultdict(list)
    for a in records(db, "stack_anchors"):
        if a["role"] != "disabled":
            groups[tuple(sorted(a["ends"]))].append(a)
    old = set()
    if exists(db, "alignments"):
        old = {tuple(sorted(row)) for row in db.execute("SELECT base,overlay FROM alignments")}
    config = settings(db)
    graph = defaultdict(list)
    for source, target in sorted(set(groups) | old):
        refs = [
            {
                "source": locate(paths[source], a["ends"][source]),
                "target": locate(paths[target], a["ends"][target]),
                "id": a["id"],
                "revision": a["revision"],
                "check": a["role"] == "check",
            }
            for a in groups[source, target]
        ]
        model = config["model"]
        if sum(not r["check"] for r in refs) >= (3 if model == "affine" else 2):
            matrix = fit_references(refs, model)
        elif (source, target) in old:
            matrix = load_alignment(db, target, source)
            model = "saved_pair"
        else:
            continue
        for start, end, mat, reverse in [
            (source, target, matrix, False),
            (target, source, np.linalg.inv(matrix), True),
        ]:
            checks = []
            for r in refs:
                if r["check"]:
                    a, b = (r["target"], r["source"]) if reverse else (r["source"], r["target"])
                    projected = (mat @ [*a, 1])[:2]
                    checks.append((r["id"], np.array(b), projected))
            graph[start].append((end, mat, model, [(r["id"], r["revision"]) for r in refs], checks))
    result = {}
    # Walk out from the reference; each entry maps a layer back to the reference.
    queue = deque([(base, np.eye(3), [], [])])
    while queue:
        name, matrix, route, checks = queue.popleft()
        if name in result:
            continue
        result[name] = dict(matrix=matrix, route=route, checks=checks)
        for other, outward, model, versions, edge_checks in graph[name]:
            inward = matrix @ np.linalg.inv(outward)
            mapped = []
            for ident, actual, predicted in edge_checks:
                a = (inward @ [*actual, 1])[:2]
                b = (inward @ [*predicted, 1])[:2]
                mapped.append(dict(id=ident, at=a.tolist(), delta=(a - b).tolist()))
            queue.append(
                (
                    other,
                    inward,
                    [dict(source=other, target=name, model=model, anchors=versions), *route],
                    checks + mapped,
                )
            )
    if use_precision:
        from precision_geometry import apply
        apply(db, project, base, layers, result)
    missing = set(layers) - result.keys()
    if missing:
        raise ValueError("No fitted path to " + base + " from " + ", ".join(sorted(missing)))
    frames = {name: result[name] for name in layers}
    revision = fingerprint(
        {name: [f["matrix"].tolist(), f["route"], stamp(paths[name])] for name, f in frames.items()}
    )
    scale = config["pixel_size_um"] if config["reference"] == base else None
    return paths, frames, revision, scale or pixel_scale(paths[base])


def preview(db, project, base, layers, roi, max_side=768, stretch=False):
    paths, frames, revision, scale = resolve(db, project, base, layers)
    images, info = [], {}
    center = np.array(roi[:2]) + np.array(roi[2:]) / 2
    measured = None
    for layer, frame in frames.items():
        if frame.get("precision"):
            from precision_geometry import point as mapped
            from precision_jobs import load
            if measured is None:
                measured = load(db, frame["precision"]["job_id"])[0]["points"]
            for p in measured:
                if p["role"] != "check" or set(p["pair"]) != {base, layer}:
                    continue
                a, b = (p["a"], p["b"]) if p["pair"][0] == base else (p["b"], p["a"])
                delta = np.asarray(a) - mapped(frame, b, reverse=True)
                frame["checks"].append(dict(id=p["id"], at=a, delta=delta.tolist()))
        gray, mask, meta = render_region(paths[layer], roi, max_side, frame, native=stretch)
        if stretch:
            lo,hi = np.percentile(gray[mask],[1,99]) if mask.any() else (0,1)
            if hi<=lo and mask.any():
                lo,hi = gray[mask].min(),gray[mask].max()
            gray = np.rint(np.clip((gray-lo)/max(float(hi-lo),1e-6),0,1)*255).astype(np.uint8)
        errors = []
        for point in frame["checks"]:
            delta = np.array(point["delta"])
            errors.append(
                dict(
                    id=point["id"],
                    distance_px=float(np.linalg.norm(center - point["at"])),
                    error_px=float(np.linalg.norm(delta)),
                    error_um=float(np.linalg.norm(delta * scale)) if scale else None,
                )
            )
        errors.sort(key=lambda p: p["distance_px"])
        info[layer] = dict(
            meta, route=frame["route"], checks=errors[:32] if frame.get("precision") else errors
        )
        images.append((layer, gray, mask))
    return dict(
        reference=base, roi=roi, pixel_size_um=scale, stack_revision=revision, layers=info
    ), images
