"""Reproducible, spatially registered inspection of saved conductor labels."""

import cv2
import numpy as np
import analysis_jobs as jobs
import multilayer_jobs as ml

PALETTE = [
    (77, 188, 253),
    (255, 176, 53),
    (79, 224, 148),
    (212, 135, 255),
    (254, 120, 128),
    (136, 218, 244),
]
DIFFUSION = (24, 207, 197)
MARKS = {
    "accepted": (105, 254, 131),
    "proposed": (255, 230, 86),
    "open": (253, 145, 67),
    "rejected": (242, 97, 128),
    "blocked": (217, 85, 97),
}


def rasters(project, run):
    with jobs.connection(project) as db:
        return [ml.part(db, run["job_id"], i)[1] for i in range(len(run["layers"]))]


def locate(run, images, xy):
    x, y, w, h = run["roi"]
    if len(xy) != 2 or not (x <= xy[0] < x + w and y <= xy[1] < y + h):
        raise ValueError("Choose a point inside the reference crop")
    result = []
    for i, arr in enumerate(images):
        for name, prefix in (("labels", f"L{i + 1}"), ("diffusion", "D")):
            if name not in arr:
                continue
            idx = int(arr[name][int(xy[1] - y), int(xy[0] - x)])
            if idx:
                ident = f"{prefix}.{idx}"
                result.append(
                    dict(
                        component=ident,
                        net_id=run["assignments"][ident],
                        layer=run["layers"][i],
                        material=run["components"][ident]["kind"],
                    )
                )
    return result


def draw(run, images, layer="", net_id="", link_id="", plain=False, window=0, highlight=None):
    if layer and layer not in run["layers"]:
        raise ValueError("Unknown layer in this run")
    if net_id and not any(g["id"] == net_id for g in run["nets"]):
        raise ValueError("Unknown net")
    x, y, w, h = run["roi"]
    focus = next((e for e in run["links"] if e["id"] == link_id), None)
    if link_id and not focus:
        raise ValueError("Unknown contact site")
    if window and (not focus or not 32 <= window <= 1536):
        raise ValueError("Choose a contact site and a window from 32..1536 px")
    chosen = set(highlight or [])
    if net_id:
        chosen.update(next(g["components"] for g in run["nets"] if g["id"] == net_id))
    if focus and not chosen:
        chosen.update(k for k in focus["ends"] if k)
    index = run["layers"].index(layer) if layer else 0
    background = images[index]["gray"]
    image = cv2.cvtColor(background, cv2.COLOR_GRAY2RGB)
    legend = {}
    if not plain:
        image = np.uint8(image * 0.43)
        for i, arr in enumerate(images):
            name = run["layers"][i]
            if layer and name != layer:
                continue
            for field, prefix, color in (
                ("labels", f"L{i + 1}", PALETTE[i]),
                ("diffusion", "D", DIFFUSION),
            ):
                if field not in arr:
                    continue
                labels = arr[field]
                legend[name + (" · OD" if field == "diffusion" else "")] = color
                keep = labels > 0
                if chosen:
                    wanted = [int(k.split(".")[1]) for k in chosen if k.startswith(prefix + ".")]
                    keep = np.isin(labels, wanted) if wanted else np.zeros_like(keep)
                image[keep] = np.uint8(image[keep] * 0.22 + np.asarray(color) * 0.78)
                # Retain contours of the layer beneath a crossing.
                borders = (
                    cv2.morphologyEx(np.uint8(keep), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                    > 0
                )
                image[borders] = color
        for edge in run["links"]:
            if layer and layer not in edge["pair"]:
                continue
            if chosen and not set(edge["ends"]) & chosen and edge is not focus:
                continue
            u, v = int(edge["xy"][0] - x), int(edge["xy"][1] - y)
            cv2.circle(image, (u, v), 4, (12, 20, 29), 3, cv2.LINE_AA)
            cv2.circle(image, (u, v), 4, MARKS[edge["state"]], 1, cv2.LINE_AA)
        if focus:
            u, v = int(focus["xy"][0] - x), int(focus["xy"][1] - y)
            for color, width in [((16, 21, 30), 4), ((255, 255, 255), 2)]:
                cv2.circle(image, (u, v), 11, color, width, cv2.LINE_AA)
        if layer in ("", run["reference"]):
            for d in run["devices"]:
                for pin, p in d["terminals"].items():
                    if chosen and p["component"] not in chosen:
                        continue
                    u, v = int(p["xy"][0] - x), int(p["xy"][1] - y)
                    cv2.drawMarker(image, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 6, 1)
    roi = run["roi"]
    if window:
        rw, rh = min(window, w), min(window, h)
        a = max(0, min(w - rw, int(focus["xy"][0] - x) - rw // 2))
        b = max(0, min(h - rh, int(focus["xy"][1] - y) - rh // 2))
        roi = [x + a, y + b, rw, rh]
        image = image[b : b + rh, a : a + rw]
    meta = dict(
        job_id=run["job_id"],
        revision=run["revision"],
        reference=run["reference"],
        roi=roi,
        background=run["layers"][index],
        layer=layer,
        net_id=net_id,
        site=focus,
        plain=plain,
        stale=run["stale"],
        colors=legend,
        marks=MARKS,
        reviewed_only=run["reviewed_only"],
        electrically_verified=False,
    )
    return meta, np.ascontiguousarray(image)
