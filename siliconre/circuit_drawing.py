"""One orthogonal schematic and digital trace layout for Qt, SVG and MCP images."""

from collections import defaultdict, deque
from functools import lru_cache
import math
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont
import numpy as np

BG = "#101b2c"
GRID = "#203049"
PANEL = "#1b2c43"
INK = "#e2edf9"
DIM = "#91a8c0"
ACCENT = "#59dfdf"
ALERT = "#ff7584"
LEVEL = {"0": "#68baff", "1": "#63e1a3", "X": "#ffc166", "Z": "#93a8c4"}
MAX_VIEW = 14


def short(label, n=15):
    return label if len(label) <= n else label[: n - 5] + "…" + label[-4:]


class Drawing:
    def __init__(self, width, height):
        self.size = (int(width), int(height))
        self.commands = []
        self.hits = []
        self.positions = {}
        self.visible = []
        self.nets = []

    def line(self, x, y, u, v, color, width=2, key="", dashed=False):
        self.commands.append(("line", (x, y, u, v), color, width, dashed))
        if key:
            self.hits.append(
                ((min(x, u) - 5, min(y, v) - 5, max(x, u) + 5, max(y, v) + 5), "net", key)
            )

    def rect(self, x, y, w, h, fill, border=None, radius=5):
        self.commands.append(("rect", (x, y, w, h), fill, border, radius))

    def dot(self, x, y, r, fill, border=None):
        self.commands.append(("dot", (x, y, r), fill, border))

    def text(self, x, y, s, color=INK, size=12, bold=False):
        self.commands.append(("text", (x, y), str(s), color, size, bold))

    def hit(self, x, y):
        for (x0, y0, x1, y1), kind, key in reversed(self.hits):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return kind, key
        return "", ""


def window(circuit, focus_net="", focus_device="", maximum=MAX_VIEW):
    devices = circuit["devices"]
    if (focus_net and focus_net not in circuit["nets"]) or (
        focus_device and focus_device not in devices
    ):
        raise ValueError("Unknown net or switch")
    if not 1 <= maximum <= MAX_VIEW:
        raise ValueError("Choose 1..14 switches in the view")
    near = defaultdict(list)
    for k in sorted(devices):
        d = devices[k]
        for n in set(d["pins"].values()):
            near[n].append(k)
    if len(devices) <= maximum:
        return sorted(devices)
    todo = deque(([focus_device] if focus_device else []) + near.get(focus_net, []))
    if not todo:
        todo.append(min(devices))
    seen = {}
    visited = set()
    while todo and len(seen) < maximum:
        key = todo.popleft()
        if key in seen:
            continue
        seen[key] = True
        for n in sorted(devices[key]["pins"].values(), key=lambda n: (len(near[n]), n)):
            if n not in visited:
                todo.extend(near[n])
                visited.add(n)
    return list(seen)


def columns(devices, visible):
    """Pair complementary MOS devices on a common gate where possible."""
    groups = defaultdict(list)
    for k in visible:
        groups[devices[k]["pins"]["G"]].append(k)
    result = []
    for group in groups.values():
        hi = [k for k in group if devices[k]["kind"] == "pmos"]
        low = [k for k in group if devices[k]["kind"] != "pmos"]
        for i in range(max(len(hi), len(low))):
            result.append((hi[i] if i < len(hi) else "", low[i] if i < len(low) else ""))
    return result


def schematic(circuit, frame, focus_net="", focus_device="", maximum=MAX_VIEW):
    visible = window(circuit, focus_net, focus_device, maximum)
    devices = circuit["devices"]
    settings = circuit["settings"]
    labels = settings["names"]
    values = frame["values"]
    pins = {k: devices[k]["pins"] for k in visible}
    live = set(n for p in pins.values() for n in p.values())
    if not live:
        live = set(list(circuit["nets"])[:15])
    if focus_net:
        live.add(focus_net)
    inputs = set(settings["inputs"])
    channels = {n for p in pins.values() for n in (p["A"], p["B"])}

    def supplied(n, v):
        return n in channels and settings["drives"].get(n) == v and n not in inputs

    top = sorted(n for n in live if supplied(n, "1"))
    bottom = sorted(n for n in live if supplied(n, "0"))
    middle = sorted(live - set(top + bottom), key=lambda n: (n not in inputs, n))
    gap = 34
    rows = {n: 44 + i * gap for i, n in enumerate(top)}
    upper = (len(top) - 1) * gap + 140 if top else 94
    has_upper = any(devices[k]["kind"] == "pmos" for k in visible)
    has_lower = any(devices[k]["kind"] != "pmos" for k in visible)
    y0 = upper + 106 if has_upper else 44 + len(top) * gap
    rows.update({n: y0 + i * gap for i, n in enumerate(middle)})
    lower = y0 + max(0, len(middle) - 1) * gap + (106 if has_lower else 0)
    rows.update({n: lower + 96 + i * gap for i, n in enumerate(bottom)})
    cols = columns(devices, visible)
    spacing = 222
    width = max(554, 222 + len(cols) * spacing)
    height = lower + (max(80, 96 + (len(bottom) - 1) * gap) if has_lower or bottom else 0) + 42
    dr = Drawing(width, height)
    dr.visible = visible
    dr.nets = list(rows)

    def color(n):
        return ALERT if n in frame["conflicts"] else LEVEL[values[n]]

    def wire(n, x, y, u, v):
        dr.line(x, y, u, v, color(n), 4 if n == focus_net else 2, n, values[n] == "Z")

    def tap(n, x, y):
        wire(n, x, y, x, rows[n])
        dr.dot(x, rows[n], 4 if n != focus_net else 5, color(n), BG)

    for n, y in rows.items():
        wire(n, 173, y, width - 29, y)
        dr.rect(
            16,
            y - 13,
            157,
            26,
            PANEL if n != focus_net else "#2b4664",
            color(n) if n == focus_net else None,
        )
        dr.text(25, y - 8, short(labels.get(n, n), 16), INK, 12, True)
        dr.rect(144, y - 10, 23, 20, color(n), radius=4)
        dr.text(151, y - 8, values[n], BG, 12, True)
        dr.hits.append(((16, y - 14, 175, y + 14), "net", n))
    symbols = []
    for col, pair in enumerate(cols):
        for ix, k in enumerate(pair):
            if not k:
                continue
            high = ix == 0
            sign = -1 if high else 1
            x, y = settings["positions"].get(
                k,
                (
                    206 + (width - 222) / 2 + (col - (len(cols) - 1) / 2) * spacing,
                    upper if high else lower,
                ),
            )
            x = min(width - 115, max(254, x))
            y = min(height - 63, max(63, y))
            dr.positions[k] = [x, y]
            p = pins[k]
            outside, inside = ("A", "B") if high else ("B", "A")
            exterior = top if high else bottom
            if p[inside] in exterior and p[outside] not in exterior:
                outside, inside = inside, outside
            g = p["G"]
            # Separate drops even when two opposing symbols have unrelated nets.
            gx = x - 58 + sign * 7
            wire(g, gx, y, x - 21, y)
            tap(g, gx, y)
            n = p[inside]
            end = y - 44 * sign
            wire(n, x, y - 21 * sign, x, end)
            wire(n, x, end, x + sign * 9, end)
            tap(n, x + sign * 9, end)
            n = p[outside]
            if n in exterior:
                tap(n, x, y + 21 * sign)
            else:
                end = y + 58 * sign
                wire(n, x, y + 21 * sign, x, end)
                wire(n, x, end, x + 89 + sign * 7, end)
                tap(n, x + 89 + sign * 7, end)
            symbols.append((k, x, y, outside if high else inside, inside if high else outside))
    for k, x, y, up, down in symbols:
        p = pins[k]
        singular = focus_device == k
        selected = singular or focus_net in p.values()
        kind = devices[k]["kind"]
        state = frame["switches"].get(k, "disabled")
        tint = {"on": ACCENT, "off": DIM, "maybe": LEVEL["X"], "disabled": "#63748b"}[state]
        if selected:
            dr.rect(x - 28, y - 32, 109, 64, "#233953", ACCENT if singular else "#426582", 8)
        dr.line(x, y - 32, x, y - 20, color(p[up]), 2, p[up])
        dr.line(x, y + 20, x, y + 32, color(p[down]), 2, p[down])
        dr.line(x - 38, y, x - 21, y, color(p["G"]), 2, p["G"])
        dr.line(x - 11, y - 15, x - 11, y + 15, INK, 2)
        if kind == "pmos":
            dr.dot(x - 16, y, 5, BG, INK)
        else:
            dr.line(x - 21, y, x - 11, y, INK)
        dr.line(x - 4, y - 15, x - 4, y + 15, tint, 4, dashed=state != "on")
        for d in (-1, 1):
            dr.line(x - 4, y + 15 * d, x, y + 15 * d, INK)
            dr.line(x, y + 15 * d, x, y + 21 * d, INK)
        dr.text(x - 27, y - 17, "G", DIM, 10)
        dr.text(x + 6, y - 29, up, DIM, 10)
        dr.text(x + 6, y + 17, down, DIM, 10)
        dr.text(x + 17, y - 25, short(k, 9), INK, 12, True)
        dr.text(x + 17, y - 7, {"nmos": "NMOS", "pmos": "PMOS", "unknown": "MOS ?"}[kind], DIM, 11)
        dr.text(x + 17, y + 10, state.upper(), tint, 10, True)
        dr.hits.append(((x - 23, y - 28, x + 76, y + 29), "device", k))
    return dr


def waveform(circuit, frames, probes=None, selected=-1):
    probes = circuit["settings"]["probes"] if probes is None else probes
    width = max(810, 160 + max(1, len(frames)) * 32)
    dx = (width - 159) / max(1, len(frames))
    d = Drawing(width, max(85, 42 + len(probes) * 38))
    if not frames or not probes:
        d.text(16, 30, "Select probe nets and run a sequence.", DIM, 14)
        return d
    if 0 <= selected < len(frames):
        d.rect(144 + dx * selected, 4, dx, d.size[1] - 10, "#213852")
    for j, f in enumerate(frames):
        x = 144 + j * dx
        d.line(x, 24, x, d.size[1] - 8, GRID, 1)
        if len(frames) <= 40 or j % 4 == 0:
            d.text(x + 5, 7, j if f.get("truth") else f["tick"], DIM, 11)
        d.hits.append(((x, 0, x + dx, d.size[1]), "frame", str(j)))
    for i, k in enumerate(probes):
        y = 48 + i * 38
        d.text(12, y - 8, short(circuit["settings"]["names"].get(k, k)), INK, 12, True)
        d.line(144, y + 10, width - 16, y + 10, GRID, 1)
        last = None
        for j, f in enumerate(frames):
            x = 144 + j * dx
            v = f["values"][k]
            z = y + {"0": 10, "1": -10, "X": 0, "Z": 0}[v]
            color = ALERT if k in f["conflicts"] else LEVEL[v]
            if last is not None and last != z:
                d.line(x, last, x, z, color, 2)
            if v == "X":
                d.line(x, y - 8, x + dx, y + 8, color, 2)
                d.line(x, y + 8, x + dx, y - 8, color, 2)
            else:
                d.line(x, z, x + dx, z, color, 2, dashed=v == "Z")
            last = z
    return d


@lru_cache(maxsize=96)
def font(size, bold):
    for name in (
        ("DejaVuSans-Bold.ttf", "arialbd.ttf", "segoeuib.ttf")
        if bold
        else ("DejaVuSans.ttf", "arial.ttf", "segoeui.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def bitmap(d, max_side=1400):
    if not 200 <= max_side <= 3000:
        raise ValueError("Choose max_side between 200 and 3000")
    scale = min(2.0, max_side / max(d.size))
    target = tuple(max(1, round(a * scale)) for a in d.size)
    factor = scale * (2 if max(target) <= 1500 else 1)
    out = Image.new("RGB", tuple(max(1, round(a * factor)) for a in d.size), BG)
    buf = ImageDraw.Draw(out)
    for kind, coords, *args in d.commands:
        xy = [v * factor for v in coords]
        if kind == "line":
            color, w, dashed = args
            x, y, u, v = xy
            size = max(1, round(w * factor))
            if dashed:
                length = math.hypot(u - x, v - y)
                parts = max(1, round(length / (7 * factor)))
                for i in range(parts):
                    a, b = i / parts, (i + 0.62) / parts
                    buf.line(
                        (x + a * (u - x), y + a * (v - y), x + b * (u - x), y + b * (v - y)),
                        fill=color,
                        width=size,
                    )
            else:
                buf.line(xy, fill=color, width=size)
        elif kind == "text":
            text, color, size, bold = args
            buf.text(
                xy, text, fill=color, font=font(max(2, round(size * factor)), bold), anchor="lt"
            )
        elif kind == "dot":
            x, y, r = xy
            buf.ellipse(
                (x - r, y - r, x + r, y + r),
                fill=args[0],
                outline=args[1],
                width=max(1, round(factor)),
            )
        else:
            x, y, w, h = xy
            fill, border, r = args
            buf.rounded_rectangle(
                (x, y, x + w, y + h),
                radius=r * factor,
                fill=fill,
                outline=border,
                width=max(1, round(factor)),
            )
    return np.asarray(out.resize(target, Image.Resampling.LANCZOS))


def svg(d):
    w, h = d.size
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="100%" height="100%" fill="{BG}"/>',
    ]
    for kind, c, *args in d.commands:
        x, y = c[:2]
        if kind == "line":
            color, size, dashed = args
            dash = ' stroke-dasharray="4 3"' if dashed else ""
            out.append(
                f'<line x1="{x}" y1="{y}" x2="{c[2]}" y2="{c[3]}" stroke="{color}" stroke-width="{size}"{dash}/>'
            )
        elif kind == "text":
            text, color, size, bold = args
            out.append(
                f'<text x="{x}" y="{y + size}" font-family="Segoe UI, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{escape(text)}</text>'
            )
        elif kind == "rect":
            fill, border, r = args
            out.append(
                f'<rect x="{x}" y="{y}" width="{c[2]}" height="{c[3]}" rx="{r}" fill="{fill}" stroke="{border or "none"}"/>'
            )
        else:
            out.append(
                f'<circle cx="{x}" cy="{y}" r="{c[2]}" fill="{args[0]}" stroke="{args[1] or "none"}"/>'
            )
    return "\n".join(out + ["</svg>"])
