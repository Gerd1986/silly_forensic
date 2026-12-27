"""Versioned tile-grid imports, resumable seam refinement and separate mosaic publication."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from uuid import uuid4

import cv2
import numpy as np

from batch_import import images_in_folder
from image_regions import layer_path
from seam_refinement import comparison_metrics, gain_ok, read_pair, reconcile, refine_pair
from stack_model import exists, get, lock, put
from tile_grid import plan_tile_grid, stitch_tile_grid, write_grid_image


def source_stamp(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def layer_name_available(db, name):
    if not name.strip() or len(name) > 200:
        raise ValueError("Provide a new layer name (1 to 200 characters)")
    if db.execute("SELECT 1 FROM layers WHERE name=? COLLATE NOCASE", (name,)).fetchone():
        raise ValueError("Layer name already exists")


def publish_files(db, project, name, build, commit=None, on_publish=None):
    """Build privately; publish the TIFF and sidecar together by one directory rename."""
    layer_name_available(db, name)
    directory = Path(project) / "stitched_layers"
    directory.mkdir(exist_ok=True, parents=True)
    dest = directory / ("grid_" + uuid4().hex)
    image = dest / "mosaic.tif"
    with tempfile.TemporaryDirectory(prefix=".stitch-", dir=directory) as work:
        staging = Path(work) / "version"
        staging.mkdir()
        data = build(staging / image.name)
        data["output"] = str(image)
        (staging / "mosaic.sources.json").write_text(
            json.dumps(data, indent=2, allow_nan=False), encoding="utf-8"
        )
        lock(db)
        layer_name_available(db, name)
        db.execute("INSERT INTO layers(name,path) VALUES(?,?)", (name, str(image)))
        if commit:
            commit(image)
        result = dict(layer=name, image=str(image), manifest=str(image.with_suffix(".sources.json")),
                      size=data["size"],review_required_edges=data.get("review_required_edges",0))
        if on_publish:
            on_publish(db,result)
        staging.rename(dest)
        try:
            db.commit()
        except BaseException:
            dest.rename(staging)
            raise
    return result

def import_folder(db, project, folder, name, overlap=None, progress=None, on_publish=None):
    paths = images_in_folder(folder, False)
    if len(paths) < 2:
        raise ValueError("Choose a folder with at least two named grid tiles")
    return publish_files(
        db,
        project,
        name,
        lambda output: stitch_tile_grid(paths, output, overlap=overlap, progress=progress),
        on_publish=on_publish,
    )


def snapshot(db, project, layer):
    path = layer_path(db, project, layer).with_suffix(".sources.json")
    raw = path.read_bytes()
    data = json.loads(raw)
    if not data.get("registration_edges") or not all(
        isinstance(s, dict) and "position" in s for s in data["sources"]
    ):
        raise ValueError("A registered tile-grid mosaic with neighbor measurements is required")
    return data, hashlib.sha256(raw).hexdigest()


def summary(run):
    return {k: v for k, v in run.items() if k not in ("stamps", "results", "indices", "layout")}


def start(db, project, layer, indices=None):
    data, digest = snapshot(db, project, layer)
    edges = data["registration_edges"]
    if indices is None:
        indices = [i for i, e in enumerate(edges) if e.get("review_required")]
    indices = list(dict.fromkeys(indices))
    if not indices or any(type(i) is not int or not 0 <= i < len(edges) for i in indices):
        raise ValueError("Select valid seam indices, or a layer with flagged seams")
    stamps = {s["path"]: source_stamp(s["path"]) for s in data["sources"]}
    run = dict(
        layer=layer,
        manifest_sha256=digest,
        stamps=stamps,
        indices=indices,
        results={},
        total=len(indices),
        processed=0,
        status="measuring",
        published=None,
    )
    return summary(put(db, "stitch_runs", run))


def current(db, project, key, expected=None):
    run = get(db, "stitch_runs", key)
    if expected is not None and run["revision"] != expected:
        raise ValueError("Run changed; reload revision")
    data, digest = snapshot(db, project, run["layer"])
    if digest != run["manifest_sha256"]:
        raise ValueError("Source manifest changed; start a new run")
    return run, data


def save(db, run):
    body = {k: v for k, v in run.items() if k not in ("id", "revision")}
    return summary(put(db, "stitch_runs", body, run["id"], run["revision"]))


def tiles_by_key(data):
    return {(s["row"], s["column"]): s for s in data["sources"]}


def pair_data(run, tiles, edge):
    a, b = [tiles[tuple(edge[k])] for k in ("first", "second")]
    for t in (a, b):
        if source_stamp(t["path"]) != run["stamps"][t["path"]]:
            raise ValueError("Source tile changed: " + t["path"])
    return a, b


def advance(db, project, key, expected, count=1):
    if not 1 <= count <= 32:
        raise ValueError("Choose 1 to 32 seams per batch")
    run, data = current(db, project, key, expected)
    if run["status"] != "measuring":
        return summary(run)
    tiles = tiles_by_key(data)
    for i in run["indices"][run["processed"] : run["processed"] + count]:
        a, b = pair_data(run, tiles, data["registration_edges"][i])
        before = np.subtract(b["position"], a["position"])
        hint = data["registration_edges"][i].get("expected_displacement")
        run["results"][str(i)] = refine_pair(*read_pair(a["path"], b["path"]), before, hint)
        run["processed"] += 1
    if run["processed"] == run["total"]:
        run["status"] = "measured"
    return save(db, run)


def finalize(db, project, key, expected):
    run, data = current(db, project, key, expected)
    if run["status"] != "measured":
        raise ValueError("Finish the seam measurements before solving the grid")
    results = {int(k): v for k, v in run["results"].items()}
    tiles = tiles_by_key(data)
    # A proposed edge must survive the global fit before it can move the
    # mosaic. Drop incompatible constraints and solve again to convergence.
    active = dict(results)
    while True:
        positions, shifts = reconcile(data["sources"], data["registration_edges"], active)
        discard = []
        for i, m in active.items():
            if m["status"] != "proposed":
                continue
            checks = [w for w in m["windows"] if w["role"] == "check"]
            held = [w["displacement"] for w in checks if w["usable"]]
            errors = np.linalg.norm(held - shifts[i], axis=1)
            # Interpolation can raise NCC even with negligible geometric gain.
            if max(errors) > 2.5 or m["baseline_error_px"] - float(np.median(errors)) < 0.5:
                discard.append(i)
                continue
            a, b = pair_data(run, tiles, data["registration_edges"][i])
            metrics = comparison_metrics(
                *read_pair(a["path"], b["path"]), checks, m["before"], shifts[i]
            )
            if not gain_ok(*metrics, 0.02):
                discard.append(i)
        if not discard:
            break
        for i in discard:
            results[i]["reason"] = "local proposal failed global validation"
            active.pop(i)
    counts = {}
    for i, m in results.items():
        first, second = pair_data(run, tiles, data["registration_edges"][i])
        checks = [w for w in m["windows"] if w["role"] == "check"]
        actual = shifts[i]
        m["applied"] = actual.tolist()
        old, new, full = comparison_metrics(
            *read_pair(first["path"], second["path"]), checks, m["before"], actual
        )
        m.update(before_metrics=old, final_metrics=new, all_final_windows=full)
        held = [w["displacement"] for w in checks if w["usable"]]
        m["final_error_px"] = (
            float(np.median(np.linalg.norm(held - actual, axis=1))) if held else None
        )
        m["validated"] = False
        if i in active and m["status"] in ("proposed", "baseline_supported"):
            supported = max(np.linalg.norm(held - actual, axis=1)) <= 2.5
            m["validated"] = bool(
                supported
                and gain_ok(old, new, full, -0.015 if m["status"] == "baseline_supported" else 0.02)
            )
        m["decision"] = (
            ("improved" if m["status"] == "proposed" else "baseline_supported")
            if m["validated"]
            else "review"
        )
        counts[m["decision"]] = counts.get(m["decision"], 0) + 1
    run.update(status="ready", layout=positions.tolist(), counts=counts)
    return save(db, run)


def list_runs(db):
    if not exists(db, "stitch_runs"):
        return []
    return [
        dict(json.loads(body), id=k, revision=r)
        for k, r, body in db.execute(
            "SELECT id,rev,json_remove(body,'$.stamps','$.results','$.indices','$.layout') FROM stitch_runs ORDER BY rowid DESC"
        )
    ]


def inspect_run(db, key, offset=0, limit=50):
    if offset < 0 or not 1 <= limit <= 200:
        raise ValueError("Use a positive page size up to 200")
    run = get(db, "stitch_runs", key)
    seams = []
    for i in run["indices"][offset : offset + limit]:
        result = run["results"].get(str(i), {})
        seams.append(dict(index=i, **{k: v for k, v in result.items() if k != "windows"}))
    return dict(summary=summary(run), seams=seams)


def compare(db, project, key, index, check_number=0):
    run, data = current(db, project, key)
    m = run["results"].get(str(index))
    if not m:
        raise ValueError("Measure this seam first")
    tile_a, tile_b = pair_data(run, tiles_by_key(data), data["registration_edges"][index])
    a, b = read_pair(tile_a["path"], tile_b["path"])
    checks = [w for w in m["windows"] if w["role"] == "check"]
    if not checks and check_number == 0:
        n = min(144, *a.shape)
        lo = np.maximum([0, 0], m["before"])
        hi = np.minimum(a.shape[::-1], np.asarray(m["before"]) + a.shape[::-1])
        xy = (
            np.clip(np.rint((lo + hi - n) / 2), [0, 0], np.array(a.shape[::-1]) - n)
            .astype(int)
            .tolist()
        )
        checks = [dict(xy=xy, size=n, role="overview only")]
    if not 0 <= check_number < len(checks):
        raise ValueError("No such held-out patch on this seam")
    w = checks[check_number]
    x, y = w["xy"]
    n = w["size"]
    left = a[y : y + n, x : x + n]
    after = m.get("applied") or m["proposal"] or m["before"]
    frames = []
    for label, delta in [
        ("Before", m["before"]),
        ("After global fit" if "applied" in m else "Local comparison", after),
    ]:
        yy, xx = np.mgrid[:n, :n].astype(np.float32)
        right = cv2.remap(
            b,
            xx + float(x - delta[0]),
            yy + float(y - delta[1]),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        frames.append((label, np.dstack([left, right, right]), None))
    return dict(
        seam=index, first=tile_a["path"], second=tile_b["path"], reference_window=w, measurement=m
    ), frames


def publish(db, project, key, expected, name, progress=None):
    run, data = current(db, project, key, expected)
    if run["status"] == "published" and run["published"]["layer"] == name:
        return run["published"]
    if run["status"] != "ready":
        raise ValueError("Finish global validation first")

    def verify():
        if any(source_stamp(p) != s for p, s in run["stamps"].items()):
            raise ValueError("Source tile changed since inspection")

    verify()

    def build(target):
        result = deepcopy(data)
        sources = result["sources"]
        plan = plan_tile_grid([s["path"] for s in sources])
        tw, th = plan["tile_size"]
        new = run["layout"]
        plan["size"] = [max(round(p[0]) + tw for p in new), max(round(p[1]) + th for p in new)]
        if np.prod(plan["size"], dtype=np.int64) > 25_000_000_000:
            raise ValueError("Mosaic exceeds size limit")
        for t, xy in zip(sources, new):
            t["position"] = xy
        tiles = tiles_by_key(result)
        for i, e in enumerate(result["registration_edges"]):
            a, b = (tiles[tuple(e[k])] for k in ("first", "second"))
            diff = np.subtract(b["position"], a["position"])
            e["fitted_displacement"] = diff.tolist()
            m = run["results"].get(str(i))
            if m:
                e["second_pass"] = m
                e["review_required"] = not m["validated"]
                if m["validated"]:
                    e.update(
                        dx=m["proposal"][0], dy=m["proposal"][1], selection="independent_windows"
                    )
            e["fit_residual_pixels"] = float(np.linalg.norm(diff - [e["dx"], e["dy"]]))
            if not m and e.get("position_hint") == "fei_xml_34683" and e["fit_residual_pixels"] > 8:
                e["review_required"] = True
        result.update(
            method="multistage_tile_grid",
            size=plan["size"],
            parent_layer=run["layer"],
            parent_manifest_sha256=run["manifest_sha256"],
            stitch_run=key,
            review_required_edges=sum(
                bool(e.get("review_required")) for e in result["registration_edges"]
            ),
            metadata_only_edges=sum(
                e.get("selection", "").startswith("metadata_only")
                for e in result["registration_edges"]
            ),
        )
        write_grid_image(plan, {k: t["position"] for k, t in tiles.items()}, target, progress)
        verify()
        return result

    def commit(path):
        current(db, project, key, expected)
        run.update(status="published", published=dict(layer=name, image=str(path)))
        save(db, run)

    return publish_files(db, project, name, build, commit)
