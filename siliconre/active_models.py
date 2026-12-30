"""Opt-in local training. Model revisions are immutable, project-local JSON.

The scanner can pin the complete small model at submission so later training
does not change queued scans. Never write image pixels or labels into the model.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

import active_learning as learning
import analysis_jobs as jobs
import analysis_store as store
import intensity
from image_regions import layer_path
import stack_model as stack


_TABLE = "active_optical_models"
_CATALOG_SITES = {"F1": (-67, 93), "G2a": (-108, 125), "G2b": (-70, 102)}
_MAX_BYTES = 16_000_000


def summary(snapshot):
    if snapshot is None:
        return {"available": False}
    model = snapshot["model"]
    learning.validate(model)
    if stack.fingerprint([snapshot["source"], model]) != snapshot["revision"]:
        raise ValueError("Pinned model checksum mismatch")
    return dict(available=True, revision=snapshot["revision"], source=snapshot["source"],
                counts=model["counts"], validation=model["validation"],
                guidance=model["guidance"], created_at=snapshot["created_at"])


def latest(db):
    if not stack.exists(db, _TABLE):
        return None
    row = db.execute(
        "SELECT revision,source,created_at,model FROM active_optical_models ORDER BY seq DESC LIMIT 1"
    ).fetchone()
    if not row:
        return None
    rev, source, stamp, body = row
    if not isinstance(body, str) or len(body) > 65536:
        raise ValueError("Invalid local model size")
    model = json.loads(body)
    learning.validate(model)
    if stack.fingerprint([source, model]) != rev:
        raise ValueError("Local model checksum mismatch")
    return dict(revision=rev, source=source, created_at=stamp, model=model)


def status(project):
    with jobs.connection(project) as db:
        return summary(latest(db))


def _save(project, samples, source):
    model = learning.train(samples)
    learning.validate(model)
    rev = stack.fingerprint([source, model])
    with jobs.connection(project, True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS active_optical_models (
            seq INTEGER PRIMARY KEY AUTOINCREMENT, revision TEXT NOT NULL, source TEXT NOT NULL,
            created_at TEXT NOT NULL, model TEXT NOT NULL)""")
        db.execute("INSERT INTO active_optical_models(revision,source,created_at,model) VALUES (?,?,?,?)",
                   (rev, source, jobs.now(), stack.encode(model)))
        return summary(latest(db))


def _label(value):
    s = str(value).strip().lower()
    if s in ("true", "1", "positive", "confirmed"):
        return True
    if s in ("false", "0", "negative", "rejected"):
        return False
    raise ValueError("Training labels must be positive/negative, confirmed/rejected or 1/0")


def _int(value):
    if type(value) is int or (isinstance(value, str) and value.strip().isdecimal()):
        return int(value)
    raise ValueError("Use integer pixel coordinates and dimensions")


def _collect(db, project, rows):
    if not isinstance(rows, list) or not 4 <= len(rows) <= learning.MAX_SAMPLES:
        raise ValueError("Provide 4..10000 labelled regions with both classes represented")
    paths, seen, samples = {}, set(), []
    pixels = 0
    for i, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict):
                raise ValueError("Expected a labelled region")
            layer = row["layer"]
            if not isinstance(layer, str) or not layer.strip():
                raise ValueError("Specify a project layer")
            if layer not in paths:
                path = layer_path(db, project, layer)
                paths[layer] = path, intensity.metadata(path)
            path, info = paths[layer]
            box = [_int(row[k]) for k in ("x", "y", "width", "height")]
            x, y, w, h = intensity._bounds(info, box)
            label = _label(row["label"])
            group = row["group"]
            if not isinstance(group, str) or not group.strip() or len(group) > 256:
                raise ValueError("Specify a nonempty source group up to 256 characters")
            ident = (str(path.resolve()), *box)
            if ident in seen:
                raise ValueError("Duplicate training region. Use one label per location")
            seen.add(ident)
            axis = row.get("axis") or ("vertical" if h >= w else "horizontal")
            if axis not in ("horizontal", "vertical"):
                raise ValueError("Axis must be horizontal or vertical")
            dx, dy = (w//2, h//6) if axis == "vertical" else (w//6, h//2)
            dx, dy = max(2, dx), max(2, dy)
            x1, y1 = max(0, x-dx), max(0, y-dy)
            roi = [x1, y1, min(x+w+dx, info["width"])-x1, min(y+h+dy, info["height"])-y1]
            pixels += roi[2]*roi[3]
            if pixels > 64_000_000 or max(roi[2:]) > 4096:
                raise ValueError("Training input exceeds 64 MP or a 4096 pixel side with context")
            raw, _ = intensity.read_native_roi(path, roi)
            samples.append(dict(features=learning.features(raw, box, roi, axis),
                                label=label, group=group.strip()))
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Training region {i} is invalid ({exc})") from exc
    return samples


def train_regions(project, rows):
    project = Path(project).resolve()
    with jobs.connection(project) as db:
        samples = _collect(db, project, rows)
    return _save(project, samples, "Labelled project regions")


def train_reviews(project):
    project = Path(project).resolve()
    rows = []
    with jobs.connection(project) as db:
        for record in store.list_records(db, "evidence"):
            src = record.get("provenance") or {}
            item = src.get("geometry") or {}
            status = record["status"]
            if (not src.get("active_job_id") or not isinstance(item, dict)
                    or item.get("kind") != "transistor" or status not in ("confirmed", "rejected")):
                continue
            # Re-read native examples only from the same registered source and review geometry.
            if (record.get("kind") != "region" or len(record["geometry"]) != 1
                    or record["geometry"][0].get("points") != item.get("outline")):
                continue
            job = jobs.record(db, src["active_job_id"])
            opts = json.loads(job["options"])
            import active_scan
            active_scan.validate(db, project, opts)
            layer = opts["layer"]
            if layer != record["geometry"][0]["layer"]:
                raise ValueError("Review layer differs from the scan")
            x, y, w, h = item["box"]
            region = opts["rois"][src["index"]]
            rows.append(dict(layer=layer, x=x, y=y, width=w, height=h, axis=item["axis"],
                             label=status, group=stack.fingerprint([layer, region])))
        if not rows:
            raise ValueError("Review transistor candidates as confirmed and rejected first")
        samples = _collect(db, project, rows)
    return _save(project, samples, "Reviewed project candidates")


def _text(path):
    if not path.is_file() or path.stat().st_size > _MAX_BYTES:
        raise ValueError("Use a regular training file up to 16 MB")
    return path.read_text(encoding="utf-8-sig")


def train_file(project, path):
    path = Path(path)
    text = _text(path)
    if path.suffix.lower() == ".csv":
        header = text.partition("\n")[0]
        rows = list(csv.DictReader(io.StringIO(text), delimiter=";" if ";" in header else ","))
    elif path.suffix.lower() == ".json":
        rows = json.loads(text)
    else:
        raise ValueError("Select CSV or JSON with labelled project regions")
    return train_regions(project, rows)


def train_catalog(project, path):
    """Import the optional 89x321 optical reference catalogue, without unpacking it.

    Match positive/reference offsets and inter-band controls in the same source
    cell. Their tentative meaning is intentionally separate from human labels.
    """
    path = Path(path).resolve()
    obj = json.loads(_text(path))
    records = obj.get("records") if isinstance(obj, dict) else None
    if not isinstance(records, list) or not 1 <= len(records) <= learning.MAX_SAMPLES//4:
        raise ValueError("Expected a Katalog.json with 1..2500 reference cells")
    archive = path.with_name("Referenzen.zip")
    if archive.resolve().parent != path.parent or not archive.is_file():
        raise ValueError("Referenzen.zip must be next to Katalog.json")
    samples, names = [], set()
    try:
        with zipfile.ZipFile(archive) as z:
            for rec in records:
                name, row, family = rec["name"], _int(rec["row"]), rec["f"]
                if (not isinstance(name, str) or not name or name in names
                        or family not in _CATALOG_SITES or not rec["logic"] or rec["checks"] != 24):
                    raise ValueError("Duplicate or incompatible catalogue entry")
                names.add(name)
                p = rec["p"]
                step = 1 if p[1][0] > p[0][0] else -1
                item = z.getinfo(name + ".u8")
                if item.file_size != 321*89:
                    raise ValueError("Catalogue patch must contain 89 x 321 native bytes")
                raw = z.read(item)
                if hashlib.sha256(raw).hexdigest() != rec["sha"]:
                    raise ValueError("Catalogue patch checksum mismatch")
                patch = np.frombuffer(raw, np.uint8).reshape(321, 89)[::(-1 if row%2 else 1), ::step]
                for label, offsets in ((True, _CATALOG_SITES[family]), (False, (-33, 38))):
                    for dy in offsets:
                        vector = learning.features(patch, [36, 160+dy-12, 31, 25],
                                                   [0, 0, 89, 321], "vertical")
                        samples.append(dict(features=vector, label=label, group=f"row-{row}"))
    except (KeyError, TypeError, IndexError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Invalid reference catalogue ({exc})") from exc
    return _save(project, samples, "Provisional standard-cell sites vs controls (weak labels)")

